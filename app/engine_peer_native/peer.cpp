#include <cyeip/Host.h>
#include <cyeip/Peer.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using Json = nlohmann::json;
namespace fs = std::filesystem;
using namespace std::chrono_literals;

#ifdef _WIN32
#define EXPORT extern "C" __declspec(dllexport)
#else
#define EXPORT extern "C" __attribute__((visibility("default")))
#endif

using Dispatch = void (*)(void *, const char *);
using Report = int (*)(const char *);

namespace {
struct Packet {
    std::string json;
    std::vector<cyeip::Resource> files;
};

struct Operation {
    static constexpr std::string_view name = "cytools.operation";
    static constexpr cyeip::Version version{1, 0};
    static constexpr cyeip::Shape shape = cyeip::Shape::unary;
    using Request = Packet;
    using Result = Packet;
};

struct Invocation {
    cyeip::detail::JobCore &job;
    Json result;
};

std::string utf8(const fs::path &path) {
    const auto data = path.u8string();
    return {data.begin(), data.end()};
}

std::string extension(const cyeip::Resource &file) {
    const auto &name = file.name();
    const auto dot = name.find_last_of('.');
    if (dot == std::string::npos || dot + 1 == name.size())
        return {};
    const auto suffix = name.substr(dot);
    if (suffix.size() > 13 || suffix.find_first_not_of(".0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ") != std::string::npos)
        return {};
    return suffix;
}

std::vector<std::string> saveFiles(const std::vector<cyeip::Resource> &files, const fs::path &directory) {
    if (files.size() > 128)
        throw std::runtime_error("Too many transferred files");
    std::vector<std::string> paths;
    for (const auto &file : files) {
        const auto path = directory / ("resource-" + std::to_string(paths.size()) + extension(file));
        if (auto saved = file.saveTo(path); !saved)
            throw std::runtime_error(saved.error().describe());
        paths.push_back(utf8(path));
    }
    return paths;
}

std::vector<cyeip::Resource> readFiles(const Json &files) {
    if (!files.is_array() || files.size() > 128)
        throw std::runtime_error("Too many transferred files");
    std::vector<cyeip::Resource> resources;
    for (const auto &path : files) {
        const auto file = cyeip::Resource::fromFile(fs::u8path(path.get<std::string>()));
        if (!file)
            throw std::runtime_error(file.error().describe());
        resources.push_back(*file);
    }
    return resources;
}

const char *response(const Json &value) {
    static thread_local std::string buffer;
    buffer = value.dump(-1, ' ', false, Json::error_handler_t::replace);
    return buffer.c_str();
}

struct Server {
    std::vector<cyeip::CapabilityBinding> capabilities;
    cyeip::Runtime runtime;
    std::unique_ptr<cyeip::host::Host> host;
    explicit Server(const Json &config) :
        runtime({.appId = config.at("app").get<std::string>(),
                 .appVersion = config.at("version").get<std::string>(), .workerThreads = 4}) {}
};

void serveOperation(cyeip::detail::JobCore &job, Dispatch dispatch, const std::string &id) {
    Invocation invocation{job, {}};
    try {
        const auto &packet = std::any_cast<const Packet &>(job.request());
        const auto params = Json{{"operation", id}, {"request", Json::parse(packet.json)},
                                 {"files", saveFiles(packet.files, job.outputDirectory() / "uploads")}, {"outputDirectory", utf8(job.outputDirectory())}}.dump();
        dispatch(&invocation, params.c_str());
        if (job.cancelRequested()) {
            job.fail({cyeip::ErrorCode::cancelled, "Engine job cancelled"});
            return;
        }
        if (invocation.result.contains("error")) {
            job.complete(Packet{invocation.result.dump(), {}});
            return;
        }
        auto files = readFiles(invocation.result.at("files"));
        invocation.result.erase("files");
        job.complete(Packet{invocation.result.dump(), std::move(files)});
    } catch (const std::exception &error) {
        job.fail({cyeip::ErrorCode::providerError, error.what()});
    }
}
} // namespace

EXPORT int cyengine_cancelled(void *job) {
    return static_cast<Invocation *>(job)->job.cancelRequested();
}
EXPORT void cyengine_progress(void *job, float fraction, const char *message) {
    static_cast<Invocation *>(job)->job.emitProgress({fraction, "engine", message});
}
EXPORT void cyengine_result(void *job, const char *data) {
    auto &result = static_cast<Invocation *>(job)->result;
    try {
        result = Json::parse(data);
    } catch (...) {
        result = {{"error", {{"code", "EngineProtocolError"}, {"message", "Invalid host result"}}}};
    }
}
EXPORT void *cyengine_open(const char *data, Dispatch dispatch, Report error) {
    try {
        const auto config = Json::parse(data);
        auto server = std::make_unique<Server>(config);
        const auto names = config.at("operations").get<std::vector<std::string>>();
        server->capabilities.reserve(names.size());
        for (const auto &id : names) {
            auto binding = cyeip::bindingOf<Operation>();
            binding.name = server->runtime.options().appId + "." + id;
            server->capabilities.push_back(std::move(binding));
            const auto &capability = server->capabilities.back();
            server->runtime.declare(capability);
            server->runtime.local().add(capability, [dispatch, id](auto &job) {
                serveOperation(job, dispatch, id);
            }, {.concurrency = 1});
        }
        cyeip::host::HostOptions options;
        options.listen = config.at("listen").get<std::string>();
        options.token = config.at("token").get<std::string>();
        options.certDirectory = config.at("certDirectory").get<std::string>();
        if (options.token.empty() || names.empty())
            throw std::runtime_error("Hosting requires a token and at least one engine operation");
        server->host = std::make_unique<cyeip::host::Host>(server->runtime, std::move(options));
        if (auto started = server->host->start(); !started)
            throw std::runtime_error(started.error().describe());
        return server.release();
    } catch (const std::exception &failure) {
        error(response({{"error", failure.what()}}));
        return nullptr;
    }
}
EXPORT const char *cyengine_host_info(void *handle) {
    auto &host = *static_cast<Server *>(handle)->host;
    return response({{"port", host.port()}, {"fingerprint", host.fingerprint()}, {"operations", host.exposed()}});
}
EXPORT void cyengine_poll(void *handle) {
    static_cast<Server *>(handle)->runtime.poll();
}
EXPORT void cyengine_close(void *handle) {
    delete static_cast<Server *>(handle);
}

EXPORT const char *cyengine_invoke(const char *data, Report report) {
    try {
        const auto config = Json::parse(data);
        auto binding = cyeip::bindingOf<Operation>();
        binding.name = config.at("app").get<std::string>() + "." + config.at("operation").get<std::string>();
        cyeip::Runtime runtime({.appId = config.at("app").get<std::string>(),
                                .appVersion = config.at("version").get<std::string>(), .workerThreads = 1});
        runtime.declare(binding);
        cyeip::peer::PeerOptions options;
        options.url = config.at("url").get<std::string>();
        options.token = config.at("token").get<std::string>();
        options.fingerprint = config.at("fingerprint").get<std::string>();
        auto &peer = cyeip::peer::addPeer(runtime, "engine", std::move(options));
        const auto deadline = std::chrono::steady_clock::now() + 12s;
        while (!peer.status().available) {
            if (report("{}"))
                return response({{"error", {{"code", "Cancelled"}, {"message", "Engine connection cancelled"}}}});
            const auto state = peer.connection();
            if (state.state == cyeip::ConnectionState::failed || std::chrono::steady_clock::now() >= deadline)
                throw std::runtime_error(state.lastError ? state.lastError->describe() : "Peer did not become ready");
            runtime.pollFor(80ms);
        }
        auto job = runtime.startErased(binding, Packet{config.at("request").dump(), readFiles(config.at("files"))},
                                       {.provider = "peer:engine"});
        job->setProgressCallback([report](const cyeip::Progress &progress) {
            report(response({{"progress", progress.fraction}, {"message", progress.message}}));
        });
        bool cancelled = false;
        while (!job->wait(80ms)) {
            if (!cancelled && report("{}")) {
                cancelled = true;
                job->cancel();
            }
        }
        if (auto error = job->error())
            return response({{"error", {{"code", "EnginePeerError"}, {"message", error->describe()}}},
                             {"provider", job->provider()}});
        const auto result = job->result();
        if (!result)
            throw std::runtime_error("Engine returned no result");
        const auto &packet = std::any_cast<const Packet &>(*result);
        auto outputs = Json::parse(packet.json);
        outputs["provider"] = job->provider();
        outputs["files"] = saveFiles(packet.files, fs::u8path(config.at("destination").get<std::string>()));
        return response(outputs);
    } catch (const std::exception &error) {
        return response({{"error", {{"code", "EnginePeerError"}, {"message", error.what()}}}});
    }
}



