// SPDX-License-Identifier: MIT
// Runs ReShade FX techniques as GPU passes inside the engine's chain. Effects are compiled by
// ReShade's own compiler (native/third_party/reshadefx, BSD-3-Clause); only its injection
// runtime is replaced, because that one needs a game swap chain.
#pragma once

#include "effect_codegen.hpp"
#include "effect_module.hpp"
#include "effect_parser.hpp"
#include "effect_preprocessor.hpp"

#include <wincodec.h>

#include <filesystem>
#include <fstream>
#include <memory>
#include <sstream>

namespace fx {

using Path = std::filesystem::path;

struct Preset {
    std::vector<std::pair<std::string, std::string>> techniques;  // name, file, in running order
    std::map<std::string, std::map<std::string, std::string>> values;  // file -> uniform -> text
    std::vector<std::pair<std::string, std::string>> definitions;
};

static std::string Trim(std::string text) {
    const auto first = text.find_first_not_of(" \t\r\n"), last = text.find_last_not_of(" \t\r\n");
    return first == std::string::npos ? std::string() : text.substr(first, last - first + 1);
}
static std::vector<std::string> Split(const std::string& text, char separator) {
    std::vector<std::string> parts;
    std::stringstream stream(text);
    for (std::string part; std::getline(stream, part, separator);)
        if (!Trim(part).empty()) parts.push_back(Trim(part));
    return parts;
}

static Preset LoadPreset(const Path& path) {
    std::ifstream file(path);
    if (!file) Fail("Cannot read ReShade preset");
    Preset preset;
    std::vector<std::string> enabled, sorting;
    std::string section, line;
    while (std::getline(file, line)) {
        line = Trim(line);
        if (line.empty() || line[0] == ';' || line[0] == '#') continue;
        if (line.front() == '[' && line.back() == ']') { section = line.substr(1, line.size() - 2); continue; }
        const auto equal = line.find('=');
        if (equal == std::string::npos) continue;
        const std::string key = Trim(line.substr(0, equal)), value = Trim(line.substr(equal + 1));
        if (section.empty() && key == "Techniques") enabled = Split(value, ',');
        else if (section.empty() && key == "TechniqueSorting") sorting = Split(value, ',');
        else if (section.empty() && key == "PreprocessorDefinitions") {
            for (const std::string& item : Split(value, ',')) {
                const auto at = item.find('=');
                preset.definitions.emplace_back(item.substr(0, at), at == std::string::npos ? "1" : item.substr(at + 1));
            }
        } else if (!section.empty()) preset.values[section][key] = value;
    }
    std::vector<std::string> ordered;
    for (const std::string& item : sorting)
        if (std::find(enabled.begin(), enabled.end(), item) != enabled.end()) ordered.push_back(item);
    for (const std::string& item : enabled)
        if (std::find(ordered.begin(), ordered.end(), item) == ordered.end()) ordered.push_back(item);
    for (const std::string& item : ordered) {
        const auto at = item.find('@');
        if (at != std::string::npos) preset.techniques.emplace_back(item.substr(0, at), item.substr(at + 1));
    }
    return preset;
}

static std::vector<Path> SearchPaths(const std::wstring& joined) {
    std::vector<Path> paths;
    std::wstringstream stream(joined);
    for (std::wstring part; std::getline(stream, part, L';');)
        if (!part.empty()) paths.emplace_back(part);
    return paths;
}
static Path Find(const std::vector<Path>& roots, const std::string& name) {
    for (const Path& root : roots) {
        std::error_code error;
        if (std::filesystem::is_regular_file(root / name, error)) return root / name;
        for (auto it = std::filesystem::recursive_directory_iterator(root, std::filesystem::directory_options::skip_permission_denied, error);
             !error && it != std::filesystem::end(it); it.increment(error))
            if (it->is_regular_file(error) && it->path().filename() == name) return it->path();
    }
    return {};
}

class Effect {
  public:
    struct Pass {
        const reshadefx::pass* info = nullptr;
        ComPtr<ID3D12PipelineState> pipeline;
        std::vector<ID3D12Resource*> targets;
        std::vector<D3D12_RESOURCE_STATES> unused;
        bool backbuffer = false;
        UINT width = 0, height = 0;
        D3D12_GPU_DESCRIPTOR_HANDLE textures{}, samplers{};
        UINT descriptor_offset = 0, sampler_offset = 0;
        std::vector<D3D12_CPU_DESCRIPTOR_HANDLE> rtvs;
    };

    Path source;
    reshadefx::effect_module module;
    std::unique_ptr<reshadefx::codegen> codegen;
    std::map<std::string, ComPtr<ID3DBlob>> shaders;
    std::vector<uint8_t> uniforms;
    ComPtr<ID3D12RootSignature> root;
    std::vector<std::pair<const reshadefx::technique*, std::vector<Pass>>> techniques;
    std::map<std::string, ComPtr<ID3D12Resource>> textures;
    std::map<std::string, DXGI_FORMAT> formats;
    std::map<std::string, bool> written;
    ComPtr<ID3D12DescriptorHeap> srv_heap, sampler_heap, rtv_heap;
    ComPtr<ID3D12Resource> constants;
    uint8_t* constants_memory = nullptr;

    void Compile(const Path& path, const std::vector<Path>& include, const Preset& preset, UINT width, UINT height, bool build_shaders = true) {
        source = path;
        reshadefx::preprocessor preprocessor;
        for (const Path& root_path : include) preprocessor.add_include_path(root_path);
        preprocessor.add_include_path(path.parent_path());
        auto define = [&](const char* name, std::string value) { preprocessor.add_macro_definition(name, std::move(value)); };
        define("__RESHADE__", "60000"); define("__RESHADE_PERFORMANCE_MODE__", "1"); define("__RENDERER__", "0xc000");
        define("__VENDOR__", "0x10de"); define("__DEVICE__", "0"); define("__APPLICATION__", "0");
        define("BUFFER_WIDTH", std::to_string(width)); define("BUFFER_HEIGHT", std::to_string(height));
        define("BUFFER_RCP_WIDTH", "(1.0 / BUFFER_WIDTH)"); define("BUFFER_RCP_HEIGHT", "(1.0 / BUFFER_HEIGHT)");
        define("BUFFER_COLOR_BIT_DEPTH", "8"); define("BUFFER_COLOR_SPACE", "1");
        for (const auto& [name, value] : preset.definitions) preprocessor.add_macro_definition(name, value);
        if (!preprocessor.append_file(path)) Fail("ReShade %s: %s", path.filename().string().c_str(), preprocessor.errors().c_str());
        codegen.reset(reshadefx::create_codegen_dxbc(50, false, false, 3));
        reshadefx::parser parser;
        if (!parser.parse(preprocessor.output(), codegen.get())) Fail("ReShade %s: %s", path.filename().string().c_str(), parser.errors().c_str());
        module = codegen->module();
        if (build_shaders) for (const auto& [name, type] : module.entry_points) {
            std::string binary, assembly, errors;
            if (!codegen->assemble_code_for_entry_point(name, binary, assembly, errors)) Fail("ReShade shader %s: %s", name.c_str(), errors.c_str());
            ComPtr<ID3DBlob> blob;
            Check(D3DCreateBlob(binary.size(), &blob), "Blob");
            std::memcpy(blob->GetBufferPointer(), binary.data(), binary.size());
            shaders[name] = blob;
        }
        uniforms.assign(module.total_uniform_size, 0);
        const std::string file = path.filename().string();
        for (const reshadefx::uniform& uniform : module.uniforms) WriteUniform(uniform, preset, file);
    }

    void WriteUniform(const reshadefx::uniform& uniform, const Preset& preset, const std::string& file) {
        const UINT components = std::min(16u, uniform.type.components());
        auto* target = reinterpret_cast<uint32_t*>(uniforms.data() + uniform.offset);
        if (uniform.has_initializer_value) std::memcpy(target, uniform.initializer_value.as_uint, std::min<size_t>(uniform.size, 16 * 4));
        const auto section = preset.values.find(file);
        if (section == preset.values.end()) return;
        const auto value = section->second.find(uniform.name);
        if (value == section->second.end()) return;
        const auto parts = Split(value->second, ',');
        for (size_t i = 0; i < parts.size() && i < components; ++i) {
            if (uniform.type.is_floating_point()) { const float number = float(std::atof(parts[i].c_str())); std::memcpy(target + i, &number, 4); }
            else target[i] = uint32_t(std::atoi(parts[i].c_str()));
        }
    }

    // Live values from the "source" annotation; the rest keep their preset value.
    void UpdateFrame(double seconds, uint32_t frame) {
        for (const reshadefx::uniform& uniform : module.uniforms)
            for (const reshadefx::annotation& note : uniform.annotations) {
                if (note.name != "source") continue;
                auto* target = uniforms.data() + uniform.offset;
                const std::string& kind = note.value.string_data;
                if (kind == "frametime") { const float value = float(1000. / 60.); std::memcpy(target, &value, 4); }
                else if (kind == "framecount") std::memcpy(target, &frame, 4);
                else if (kind == "timer") { const float value = float(seconds * 1000.); std::memcpy(target, &value, 4); }
            }
        std::memcpy(constants_memory, uniforms.data(), uniforms.size());
    }
};

static std::string Quote(const std::string& text) {
    std::string out = "\"";
    for (const char c : text) {
        if (c == '"' || c == '\\') { out += '\\'; out += c; }
        else if (static_cast<unsigned char>(c) < 32) { char code[8]; std::snprintf(code, sizeof(code), "\\u%04x", unsigned(static_cast<unsigned char>(c))); out += code; }
        else out += c;
    }
    return out + "\"";
}

// Everything the interface needs to build its controls, as one JSON object on stdout.
static void Describe(const Path& path, const std::vector<Path>& roots) {
    Preset none;
    Effect effect;
    effect.Compile(path, roots, none, 3840, 2160, false);
    std::string out = "{\"file\":" + Quote(path.filename().string()) + ",\"techniques\":[";
    auto note = [](const std::vector<reshadefx::annotation>& notes, const char* name) {
        return std::find_if(notes.begin(), notes.end(), [&](const reshadefx::annotation& a) { return a.name == name; });
    };
    bool first = true;
    for (const reshadefx::technique& technique : effect.module.techniques) {
        out += first ? "" : ","; first = false;
        const auto label = note(technique.annotations, "ui_label");
        const auto hidden = note(technique.annotations, "hidden");
        const auto enabled = note(technique.annotations, "enabled");
        out += "{\"name\":" + Quote(technique.name) + ",\"label\":" + Quote(label != technique.annotations.end() ? label->value.string_data : technique.name);
        out += std::string(",\"hidden\":") + (hidden != technique.annotations.end() && hidden->value.as_uint[0] ? "true" : "false");
        out += std::string(",\"enabled\":") + (enabled != technique.annotations.end() && enabled->value.as_uint[0] ? "true" : "false") + "}";
    }
    out += "],\"uniforms\":[";
    first = true;
    for (const reshadefx::uniform& uniform : effect.module.uniforms) {
        if (note(uniform.annotations, "source") != uniform.annotations.end()) continue;
        out += first ? "" : ","; first = false;
        const bool floating = uniform.type.is_floating_point();
        const UINT components = std::min(16u, uniform.type.components());
        std::string kind = floating ? "float" : uniform.type.is_boolean() ? "bool" : "int";
        out += "{\"name\":" + Quote(uniform.name) + ",\"type\":" + Quote(kind) + ",\"value\":[";
        const auto* raw = reinterpret_cast<const uint32_t*>(effect.uniforms.data() + uniform.offset);
        for (UINT i = 0; i < components; ++i) {
            char number[64];
            if (floating) { float value; std::memcpy(&value, raw + i, 4); std::snprintf(number, sizeof(number), "%.6g", value); }
            else std::snprintf(number, sizeof(number), "%d", int(raw[i]));
            out += (i ? "," : "") + std::string(number);
        }
        out += "]";
        for (const char* key : {"ui_type", "ui_label", "ui_tooltip", "ui_category", "ui_items"}) {
            const auto found = note(uniform.annotations, key);
            if (found != uniform.annotations.end()) out += "," + Quote(key) + ":" + Quote(found->value.string_data);
        }
        for (const char* key : {"ui_min", "ui_max", "ui_step"}) {
            const auto found = note(uniform.annotations, key);
            if (found == uniform.annotations.end()) continue;
            char number[64];
            std::snprintf(number, sizeof(number), "%.6g", found->type.is_floating_point() ? double(found->value.as_float[0]) : double(found->value.as_int[0]));
            out += "," + Quote(key) + ":" + number;
        }
        out += "}";
    }
    out += "]}\n";
    std::fwrite(out.data(), 1, out.size(), stdout);
}

// One copy of every texture per eye: temporal effects must not see the other eye.
class Chain {
  public:
    bool Load(const std::wstring& preset_path, const std::wstring& shader_roots, const std::wstring& texture_roots, float mix, UINT width, UINT height) {
        mix_ = mix; width_ = width; height_ = height;
        preset_ = LoadPreset(preset_path);
        const std::vector<Path> roots = SearchPaths(shader_roots);
        std::map<std::string, std::vector<std::string>> by_file;
        for (const auto& [technique, file] : preset_.techniques) by_file[file].push_back(technique);
        texture_roots_ = SearchPaths(texture_roots);
        for (const auto& [technique, file] : preset_.techniques) {
            auto found = std::find_if(effects_.begin(), effects_.end(), [&](const std::unique_ptr<Effect>& e) { return e->source.filename() == file; });
            if (found != effects_.end()) continue;
            const Path path = Find(roots, file);
            if (path.empty()) Fail("ReShade: %s not found in the shader folders", file.c_str());
            auto effect = std::make_unique<Effect>();
            effect->Compile(path, roots, preset_, width, height);
            effects_.push_back(std::move(effect));
        }
        for (auto& effect : effects_) Prepare(*effect, by_file[effect->source.filename().string()]);
        work_ = Texture(width, height, kRgba, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        color_ = Texture(width, height, kRgba, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_FLAG_NONE);
        depth_ = Texture(width, height, DXGI_FORMAT_R32_FLOAT, kReadable, D3D12_RESOURCE_FLAG_NONE);
        for (auto& effect : effects_) Bind(*effect);
        return true;
    }

    ID3D12Resource* Output() const { return work_.Get(); }

    // Leaves the processed image in Output(), readable by the next stage.
    void Run(ID3D12Resource* input, Passes& passes, double seconds, uint32_t frame) {
        const D3D12_RESOURCE_BARRIER begin[] = {Transition(work_.Get(), kReadable, D3D12_RESOURCE_STATE_COPY_DEST), Transition(input, kReadable, D3D12_RESOURCE_STATE_COPY_SOURCE)};
        g_list->ResourceBarrier(frame_ ? 2 : 1, frame_ ? begin : begin + 1);
        if (!frame_) { auto first = Transition(work_.Get(), D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_DEST); g_list->ResourceBarrier(1, &first); }
        g_list->CopyResource(work_.Get(), input);
        const D3D12_RESOURCE_BARRIER after[] = {Transition(work_.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_RENDER_TARGET), Transition(input, D3D12_RESOURCE_STATE_COPY_SOURCE, kReadable)};
        g_list->ResourceBarrier(2, after);
        ++frame_;
        for (auto& effect : effects_) {
            effect->UpdateFrame(seconds, frame);
            ID3D12DescriptorHeap* heaps[] = {effect->srv_heap.Get(), effect->sampler_heap.Get()};
            for (auto& [technique, list] : effect->techniques)
                for (Effect::Pass& pass : list) {
                    g_list->SetDescriptorHeaps(2, heaps);
                    Draw(*effect, pass);
                }
        }
        if (mix_ < 1.f) Blend(input, passes);
        auto finish = Transition(work_.Get(), D3D12_RESOURCE_STATE_RENDER_TARGET, kReadable);
        g_list->ResourceBarrier(1, &finish);
    }

  private:
    void Prepare(Effect& effect, const std::vector<std::string>& wanted) {
        for (const reshadefx::texture& info : effect.module.textures) {
            if (!info.semantic.empty()) continue;
            const UINT width = info.width, height = info.height;
            DXGI_FORMAT format = static_cast<DXGI_FORMAT>(info.format);
            effect.formats[info.unique_name] = format;
            bool render_target = info.render_target;
            effect.textures[info.unique_name] = Texture(width, height, format, render_target ? D3D12_RESOURCE_STATE_RENDER_TARGET : D3D12_RESOURCE_STATE_COPY_DEST,
                                                        render_target ? D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET : D3D12_RESOURCE_FLAG_NONE);
            ID3D12Resource* resource = effect.textures[info.unique_name].Get();
            auto file = std::find_if(info.annotations.begin(), info.annotations.end(), [](const reshadefx::annotation& a) { return a.name == "source"; });
            if (!render_target) {
                if (file != info.annotations.end()) Upload(resource, format, width, height, file->value.string_data);
                auto ready = Transition(resource, D3D12_RESOURCE_STATE_COPY_DEST, kReadable);
                g_list->ResourceBarrier(1, &ready);
            } else {
                auto ready = Transition(resource, D3D12_RESOURCE_STATE_RENDER_TARGET, kReadable);
                g_list->ResourceBarrier(1, &ready);
            }
        }
        D3D12_DESCRIPTOR_RANGE ranges[2]{};
        ranges[0] = {D3D12_DESCRIPTOR_RANGE_TYPE_SRV, kTextureSlots, 0, 0, 0};
        ranges[1] = {D3D12_DESCRIPTOR_RANGE_TYPE_SAMPLER, kSamplerSlots, 0, 0, 0};
        D3D12_ROOT_PARAMETER parameters[3]{};
        parameters[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
        parameters[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
        parameters[1].DescriptorTable = {1, &ranges[0]};
        parameters[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
        parameters[2].DescriptorTable = {1, &ranges[1]};
        D3D12_ROOT_SIGNATURE_DESC desc{3, parameters};
        ComPtr<ID3DBlob> blob, errors;
        Check(D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &blob, &errors), "FX root signature");
        Check(g_device->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(), IID_PPV_ARGS(&effect.root)), "FX root signature");
        const UINT64 bytes = std::max<UINT64>(256, (UINT64(effect.uniforms.size()) + 255) & ~UINT64(255));
        effect.constants = Buffer(bytes, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
        Check(effect.constants->Map(0, nullptr, reinterpret_cast<void**>(&effect.constants_memory)), "FX constants");
        for (const reshadefx::technique& technique : effect.module.techniques) {
            if (std::find(wanted.begin(), wanted.end(), technique.name) == wanted.end()) continue;
            std::vector<Effect::Pass> list;
            for (const reshadefx::pass& info : technique.passes) {
                if (!info.cs_entry_point.empty()) Fail("ReShade %s: compute passes are not supported yet", technique.name.c_str());
                list.push_back({&info});
            }
            effect.techniques.emplace_back(&technique, std::move(list));
        }
    }

    void Bind(Effect& effect) {
        UINT total = 0;
        for (auto& [technique, list] : effect.techniques) total += UINT(list.size());
        D3D12_DESCRIPTOR_HEAP_DESC srv{D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, std::max(1u, total) * kTextureSlots, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE};
        D3D12_DESCRIPTOR_HEAP_DESC sampler{D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER, std::max(1u, total) * kSamplerSlots, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE};
        D3D12_DESCRIPTOR_HEAP_DESC rtv{D3D12_DESCRIPTOR_HEAP_TYPE_RTV, std::max(1u, total) * 8, D3D12_DESCRIPTOR_HEAP_FLAG_NONE};
        Check(g_device->CreateDescriptorHeap(&srv, IID_PPV_ARGS(&effect.srv_heap)), "FX heap");
        Check(g_device->CreateDescriptorHeap(&sampler, IID_PPV_ARGS(&effect.sampler_heap)), "FX heap");
        Check(g_device->CreateDescriptorHeap(&rtv, IID_PPV_ARGS(&effect.rtv_heap)), "FX heap");
        const UINT srv_stride = g_device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
        const UINT sampler_stride = g_device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER);
        const UINT rtv_stride = g_device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV);
        UINT index = 0;
        for (auto& [technique, list] : effect.techniques)
            for (Effect::Pass& pass : list) {
                const reshadefx::pass& info = *pass.info;
                auto srv_cpu = effect.srv_heap->GetCPUDescriptorHandleForHeapStart();
                srv_cpu.ptr += SIZE_T(index) * kTextureSlots * srv_stride;
                pass.textures = effect.srv_heap->GetGPUDescriptorHandleForHeapStart();
                pass.textures.ptr += UINT64(index) * kTextureSlots * srv_stride;
                for (UINT slot = 0; slot < kTextureSlots; ++slot) {
                    auto cpu = srv_cpu; cpu.ptr += SIZE_T(slot) * srv_stride;
                    View(depth_.Get(), DXGI_FORMAT_R32_FLOAT, cpu);
                }
                for (const reshadefx::texture_binding& binding : info.texture_bindings) {
                    const reshadefx::texture& texture = effect.module.textures[binding.index];
                    auto cpu = srv_cpu; cpu.ptr += SIZE_T(binding.entry_point_binding) * srv_stride;
                    if (texture.semantic == "COLOR") View(color_.Get(), kRgba, cpu);
                    else if (texture.semantic == "DEPTH") View(depth_.Get(), DXGI_FORMAT_R32_FLOAT, cpu);
                    else if (auto it = effect.textures.find(texture.unique_name); it != effect.textures.end()) View(it->second.Get(), effect.formats[texture.unique_name], cpu);
                }
                auto sampler_cpu = effect.sampler_heap->GetCPUDescriptorHandleForHeapStart();
                sampler_cpu.ptr += SIZE_T(index) * kSamplerSlots * sampler_stride;
                pass.samplers = effect.sampler_heap->GetGPUDescriptorHandleForHeapStart();
                pass.samplers.ptr += UINT64(index) * kSamplerSlots * sampler_stride;
                for (UINT slot = 0; slot < kSamplerSlots; ++slot) {
                    auto cpu = sampler_cpu; cpu.ptr += SIZE_T(slot) * sampler_stride;
                    MakeSampler({}, cpu);
                }
                for (const reshadefx::sampler_binding& binding : info.sampler_bindings) {
                    auto cpu = sampler_cpu; cpu.ptr += SIZE_T(binding.entry_point_binding) * sampler_stride;
                    MakeSampler(effect.module.samplers[binding.index], cpu);
                }
                D3D12_GRAPHICS_PIPELINE_STATE_DESC state{};
                state.pRootSignature = effect.root.Get();
                auto vs = effect.shaders.find(info.vs_entry_point), ps = effect.shaders.find(info.ps_entry_point);
                if (vs == effect.shaders.end() || ps == effect.shaders.end()) Fail("ReShade %s: pass without shaders", technique->name.c_str());
                state.VS = {vs->second->GetBufferPointer(), vs->second->GetBufferSize()};
                state.PS = {ps->second->GetBufferPointer(), ps->second->GetBufferSize()};
                UINT count = 0;
                for (int target = 0; target < 8 && !info.render_target_names[target].empty(); ++target) ++count;
                pass.backbuffer = count == 0;
                pass.width = info.viewport_width ? info.viewport_width : width_;
                pass.height = info.viewport_height ? info.viewport_height : height_;
                auto rtv_cpu = effect.rtv_heap->GetCPUDescriptorHandleForHeapStart();
                rtv_cpu.ptr += SIZE_T(index) * 8 * rtv_stride;
                for (UINT target = 0; target < std::max(1u, count); ++target) {
                    auto handle = rtv_cpu; handle.ptr += SIZE_T(target) * rtv_stride;
                    ID3D12Resource* resource = work_.Get();
                    DXGI_FORMAT format = kRgba;
                    if (!pass.backbuffer) {
                        auto named = std::find_if(effect.module.textures.begin(), effect.module.textures.end(), [&](const reshadefx::texture& t) { return t.unique_name == info.render_target_names[target]; });
                        if (named == effect.module.textures.end()) Fail("ReShade: unknown render target %s", info.render_target_names[target].c_str());
                        resource = effect.textures[named->unique_name].Get();
                        format = effect.formats[named->unique_name];
                        if (!info.viewport_width) { pass.width = named->width; pass.height = named->height; }
                    }
                    g_device->CreateRenderTargetView(resource, nullptr, handle);
                    pass.rtvs.push_back(handle);
                    pass.targets.push_back(resource);
                    state.RTVFormats[target] = format;
                    auto& blend = state.BlendState.RenderTarget[target];
                    blend.BlendEnable = info.blend_enable[target];
                    blend.SrcBlend = Factor(info.source_color_blend_factor[target]);
                    blend.DestBlend = Factor(info.dest_color_blend_factor[target]);
                    blend.BlendOp = D3D12_BLEND_OP(int(info.color_blend_op[target]));
                    blend.SrcBlendAlpha = Factor(info.source_alpha_blend_factor[target]);
                    blend.DestBlendAlpha = Factor(info.dest_alpha_blend_factor[target]);
                    blend.BlendOpAlpha = D3D12_BLEND_OP(int(info.alpha_blend_op[target]));
                    blend.LogicOp = D3D12_LOGIC_OP_NOOP;
                    blend.RenderTargetWriteMask = info.render_target_write_mask[target];
                }
                state.BlendState.IndependentBlendEnable = TRUE;
                state.SampleMask = UINT_MAX;
                state.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
                state.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
                state.RasterizerState.DepthClipEnable = TRUE;
                state.PrimitiveTopologyType = info.topology == reshadefx::primitive_topology::point_list ? D3D12_PRIMITIVE_TOPOLOGY_TYPE_POINT
                    : info.topology <= reshadefx::primitive_topology::line_strip ? D3D12_PRIMITIVE_TOPOLOGY_TYPE_LINE : D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
                state.NumRenderTargets = std::max(1u, count);
                state.SampleDesc.Count = 1;
                Check(g_device->CreateGraphicsPipelineState(&state, IID_PPV_ARGS(&pass.pipeline)), "FX pipeline");
                ++index;
            }
    }

    static D3D12_BLEND Factor(reshadefx::blend_factor value) {
        using F = reshadefx::blend_factor;
        switch (value) {
            case F::zero: return D3D12_BLEND_ZERO;
            case F::one: return D3D12_BLEND_ONE;
            case F::source_color: return D3D12_BLEND_SRC_COLOR;
            case F::one_minus_source_color: return D3D12_BLEND_INV_SRC_COLOR;
            case F::dest_color: return D3D12_BLEND_DEST_COLOR;
            case F::one_minus_dest_color: return D3D12_BLEND_INV_DEST_COLOR;
            case F::source_alpha: return D3D12_BLEND_SRC_ALPHA;
            case F::one_minus_source_alpha: return D3D12_BLEND_INV_SRC_ALPHA;
            case F::dest_alpha: return D3D12_BLEND_DEST_ALPHA;
            default: return D3D12_BLEND_INV_DEST_ALPHA;
        }
    }
    static void View(ID3D12Resource* resource, DXGI_FORMAT format, D3D12_CPU_DESCRIPTOR_HANDLE handle) {
        D3D12_SHADER_RESOURCE_VIEW_DESC view{};
        view.Format = format; view.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
        view.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING; view.Texture2D.MipLevels = 1;
        g_device->CreateShaderResourceView(resource, &view, handle);
    }
    static void MakeSampler(const reshadefx::sampler_desc& info, D3D12_CPU_DESCRIPTOR_HANDLE handle) {
        D3D12_SAMPLER_DESC desc{};
        desc.Filter = static_cast<D3D12_FILTER>(info.filter);
        desc.AddressU = static_cast<D3D12_TEXTURE_ADDRESS_MODE>(info.address_u);
        desc.AddressV = static_cast<D3D12_TEXTURE_ADDRESS_MODE>(info.address_v);
        desc.AddressW = static_cast<D3D12_TEXTURE_ADDRESS_MODE>(info.address_w);
        desc.MipLODBias = info.lod_bias; desc.MaxAnisotropy = 1;
        desc.ComparisonFunc = D3D12_COMPARISON_FUNC_NEVER;
        desc.MinLOD = info.min_lod; desc.MaxLOD = info.max_lod;
        g_device->CreateSampler(&desc, handle);
    }

    void Draw(Effect& effect, Effect::Pass& pass) {
        if (pass.backbuffer) {
            const D3D12_RESOURCE_BARRIER begin[] = {Transition(work_.Get(), D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_SOURCE), Transition(color_.Get(), color_ready_ ? kReadable : D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_DEST)};
            g_list->ResourceBarrier(color_ready_ ? 2 : 1, begin);
            g_list->CopyResource(color_.Get(), work_.Get());
            const D3D12_RESOURCE_BARRIER end[] = {Transition(work_.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_RENDER_TARGET), Transition(color_.Get(), D3D12_RESOURCE_STATE_COPY_DEST, kReadable)};
            g_list->ResourceBarrier(2, end);
            color_ready_ = true;
        } else {
            if (!color_ready_) {
                auto first = Transition(color_.Get(), D3D12_RESOURCE_STATE_COPY_DEST, kReadable);
                g_list->ResourceBarrier(1, &first);
                color_ready_ = true;
            }
            for (ID3D12Resource* target : pass.targets) { auto write = Transition(target, kReadable, D3D12_RESOURCE_STATE_RENDER_TARGET); g_list->ResourceBarrier(1, &write); }
        }
        const FLOAT clear[4] = {0, 0, 0, 0};
        if (pass.info->clear_render_targets && !pass.backbuffer) for (auto handle : pass.rtvs) g_list->ClearRenderTargetView(handle, clear, 0, nullptr);
        g_list->OMSetRenderTargets(UINT(pass.rtvs.size()), pass.rtvs.data(), FALSE, nullptr);
        D3D12_VIEWPORT viewport{0, 0, float(pass.width), float(pass.height), 0, 1};
        D3D12_RECT scissor{0, 0, LONG(pass.width), LONG(pass.height)};
        g_list->RSSetViewports(1, &viewport); g_list->RSSetScissorRects(1, &scissor);
        g_list->SetGraphicsRootSignature(effect.root.Get());
        g_list->SetPipelineState(pass.pipeline.Get());
        g_list->SetGraphicsRootConstantBufferView(0, effect.constants->GetGPUVirtualAddress());
        g_list->SetGraphicsRootDescriptorTable(1, pass.textures);
        g_list->SetGraphicsRootDescriptorTable(2, pass.samplers);
        using T = reshadefx::primitive_topology;
        const T topology = pass.info->topology;
        g_list->IASetPrimitiveTopology(topology == T::point_list ? D3D_PRIMITIVE_TOPOLOGY_POINTLIST : topology == T::line_list ? D3D_PRIMITIVE_TOPOLOGY_LINELIST
            : topology == T::line_strip ? D3D_PRIMITIVE_TOPOLOGY_LINESTRIP : topology == T::triangle_strip ? D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP : D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        g_list->DrawInstanced(pass.info->num_vertices, 1, 0, 0);
        if (!pass.backbuffer)
            for (ID3D12Resource* target : pass.targets) { auto read = Transition(target, D3D12_RESOURCE_STATE_RENDER_TARGET, kReadable); g_list->ResourceBarrier(1, &read); }
    }

    void Blend(ID3D12Resource* input, Passes& passes) {
        auto to_write = Transition(work_.Get(), D3D12_RESOURCE_STATE_RENDER_TARGET, kWrite);
        g_list->ResourceBarrier(1, &to_write);
        Constants c{{0, 0}, {int(width_), int(height_)}, {int(width_), int(height_)}, {mix_, 0.f}};
        passes.Dispatch("MixColor", c, width_, height_, input, kRgba, nullptr, kRgba, work_.Get(), kRgba, nullptr, kRgba);
        const D3D12_RESOURCE_BARRIER done[] = {WriteBarrier(work_.Get()), Transition(work_.Get(), kWrite, D3D12_RESOURCE_STATE_RENDER_TARGET)};
        g_list->ResourceBarrier(2, done);
    }

    // Lookup textures load through WIC; missing ones stay black, like a failed source in ReShade.
    void Upload(ID3D12Resource* target, DXGI_FORMAT format, UINT width, UINT height, const std::string& name) {
        const Path path = Find(texture_roots_, name);
        if (path.empty() || (format != DXGI_FORMAT_R8G8B8A8_UNORM && format != DXGI_FORMAT_R8G8B8A8_UNORM_SRGB)) {
            std::fprintf(stderr, "ReShade texture skipped: %s\n", name.c_str());
            return;
        }
        ComPtr<IWICImagingFactory> factory;
        ComPtr<IWICBitmapDecoder> decoder;
        ComPtr<IWICBitmapFrameDecode> frame;
        ComPtr<IWICFormatConverter> converter;
        ComPtr<IWICBitmapScaler> scaler;
        Check(CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(&factory)), "WIC");
        if (FAILED(factory->CreateDecoderFromFilename(path.c_str(), nullptr, GENERIC_READ, WICDecodeMetadataCacheOnDemand, &decoder))) { std::fprintf(stderr, "ReShade texture skipped: %s\n", name.c_str()); return; }
        Check(decoder->GetFrame(0, &frame), "WIC frame");
        Check(factory->CreateBitmapScaler(&scaler), "WIC scaler");
        Check(scaler->Initialize(frame.Get(), width, height, WICBitmapInterpolationModeLinear), "WIC scaler");
        Check(factory->CreateFormatConverter(&converter), "WIC converter");
        Check(converter->Initialize(scaler.Get(), GUID_WICPixelFormat32bppRGBA, WICBitmapDitherTypeNone, nullptr, 0., WICBitmapPaletteTypeCustom), "WIC converter");
        const UINT pitch = (width * 4 + 255) & ~255u;
        auto staging = Buffer(UINT64(pitch) * height, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
        uint8_t* mapped = nullptr;
        Check(staging->Map(0, nullptr, reinterpret_cast<void**>(&mapped)), "FX upload");
        Check(converter->CopyPixels(nullptr, pitch, pitch * height, mapped), "WIC copy");
        staging->Unmap(0, nullptr);
        CopyIn(target, staging.Get(), 0, format, width, height, pitch);
        uploads_.push_back(staging);
    }

    static constexpr UINT kTextureSlots = 32, kSamplerSlots = 16;
    Preset preset_;
    std::vector<Path> texture_roots_;
    std::vector<std::unique_ptr<Effect>> effects_;
    std::vector<ComPtr<ID3D12Resource>> uploads_;
    ComPtr<ID3D12Resource> work_, color_, depth_;
    float mix_ = 1.f;
    UINT width_ = 0, height_ = 0;
    uint64_t frame_ = 0;
    bool color_ready_ = false;
};

}  // namespace fx
