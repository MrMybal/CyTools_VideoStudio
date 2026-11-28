// SPDX-License-Identifier: MIT
// NGX loading and parameter contract based on kos94ok/ComfyUI-DLSS5-NR-Linux. See native/THIRD_PARTY.md.
//
// Measures DLSS 5 NR and DLSS SR on GPU textures, with no VE_CLI and no readback in
// the timed path: this is the real GPU cost of each pass, per eye, on this machine.
//   nr_sr_probe <runtime dir> <width> <height> <nr|sr|nrsr|srnr> [frames] [eyes] [perf quality]
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_4.h>
#include <wrl/client.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <vector>

using Microsoft::WRL::ComPtr;
using NGXResult = int;
static constexpr NGXResult NGX_SUCCESS = 1;
static constexpr int FEATURE_DLSS = 1, FEATURE_NR = 18;
static constexpr int NR_POSTPASS_QUALITY = 6;
static constexpr int SDK_VERSION = 0x15;
// Identifiers the signed runtime accepts; see docs/LEGAL_NOTES.md of the reference project.
static constexpr unsigned long long APP_ID = 141959980ULL;
static constexpr const char* PROJECT_ID = "53f803cc-a12f-4d69-90d5-19b7599cad19";

struct NGXHandle { unsigned int Id; };
struct NGXParameter;
struct NGXPathListInfo { wchar_t const* const* Path; unsigned int Length; };
enum NGXLoggingLevel { NGX_LOG_OFF = 0, NGX_LOG_ON = 1, NGX_LOG_VERBOSE = 2 };
using NGXLogCallback = void(__cdecl*)(const char*, NGXLoggingLevel, int);
struct NGXLoggingInfo { NGXLogCallback Callback; NGXLoggingLevel Level; bool DisableOtherSinks; };
struct NGXFeatureCommonInfo { NGXPathListInfo Paths; void* Internal; NGXLoggingInfo Logging; };

using InitProjectFn = NGXResult(__cdecl*)(const char*, int, const char*, const wchar_t*, ID3D12Device*, int, const void*);
using ParamsFn = NGXResult(__cdecl*)(NGXParameter**);
using CreateFn = NGXResult(__cdecl*)(ID3D12GraphicsCommandList*, int, NGXParameter*, NGXHandle**);
using EvaluateFn = NGXResult(__cdecl*)(ID3D12GraphicsCommandList*, const NGXHandle*, const NGXParameter*, void*);
using ReleaseFn = NGXResult(__cdecl*)(NGXHandle*);
using ShimInitFn = NGXResult(__cdecl*)(void*, unsigned long long, const wchar_t*, ID3D12Device*, int, const void*);
using ShimCreateFn = NGXResult(__cdecl*)(void*, ID3D12GraphicsCommandList*, int, NGXParameter*, NGXHandle**);
using ShimEvaluateFn = NGXResult(__cdecl*)(void*, ID3D12GraphicsCommandList*, const NGXHandle*, const NGXParameter*, void*);

static ComPtr<ID3D12Device> g_device;
static ComPtr<ID3D12CommandQueue> g_queue;
static ComPtr<ID3D12CommandAllocator> g_allocator;
static ComPtr<ID3D12GraphicsCommandList> g_list;
static ComPtr<ID3D12Fence> g_fence;
static UINT64 g_fence_value = 0;
static NGXParameter* g_params = nullptr;
static EvaluateFn g_core_evaluate = nullptr, g_nr_evaluate = nullptr;
static CreateFn g_core_create = nullptr, g_nr_create = nullptr;
static ShimEvaluateFn g_shim_evaluate = nullptr;
static ShimCreateFn g_shim_create = nullptr;

[[noreturn]] static void Fail(const char* format, ...) {
    va_list args; va_start(args, format);
    std::vfprintf(stderr, format, args); va_end(args);
    std::fputc('\n', stderr);
    std::exit(1);
}
static void Check(HRESULT hr, const char* what) { if (FAILED(hr)) Fail("%s failed: 0x%08X", what, static_cast<unsigned>(hr)); }

// The NGX map is built with these overload slots: 0 resource, 2 pointer, 3 integer, 6 float.
static void** Table() { return *reinterpret_cast<void***>(g_params); }
static void SetUInt(const char* key, unsigned value) { reinterpret_cast<void(*)(void*, const char*, unsigned)>(Table()[3])(g_params, key, value); }
static void SetFloat(const char* key, float value) { reinterpret_cast<void(*)(void*, const char*, float)>(Table()[6])(g_params, key, value); }
static void SetResource(const char* key, ID3D12Resource* value) { reinterpret_cast<void(*)(void*, const char*, unsigned long long)>(Table()[0])(g_params, key, reinterpret_cast<unsigned long long>(value)); }
static void SetPointer(const char* key, void* value) { reinterpret_cast<void(*)(void*, const char*, void*)>(Table()[2])(g_params, key, value); }

static NGXResult __cdecl ScalingRatio(NGXParameter* parameters) {
    if (!parameters) return static_cast<NGXResult>(0xBAD00005);
    reinterpret_cast<void(*)(void*, const char*, float)>((*reinterpret_cast<void***>(parameters))[6])(parameters, "DLSSNR.ScalingRatio", 1.f);
    return NGX_SUCCESS;
}

static void __cdecl NgxLog(const char* message, NGXLoggingLevel, int) {
    if (std::getenv("CYVR_NGX_LOG")) std::fprintf(stderr, "[ngx] %s", message);
}

static void Submit() {
    Check(g_list->Close(), "Close");
    ID3D12CommandList* lists[] = {g_list.Get()};
    g_queue->ExecuteCommandLists(1, lists);
    Check(g_queue->Signal(g_fence.Get(), ++g_fence_value), "Signal");
    if (g_fence->GetCompletedValue() < g_fence_value) {
        HANDLE event = CreateEventW(nullptr, FALSE, FALSE, nullptr);
        g_fence->SetEventOnCompletion(g_fence_value, event);
        if (WaitForSingleObject(event, 60000) != WAIT_OBJECT_0) Fail("GPU work timed out");
        CloseHandle(event);
    }
    Check(g_device->GetDeviceRemovedReason(), "Device");
    Check(g_allocator->Reset(), "Allocator reset");
    Check(g_list->Reset(g_allocator.Get(), nullptr), "List reset");
}

static D3D12_RESOURCE_BARRIER Transition(ID3D12Resource* resource, D3D12_RESOURCE_STATES before, D3D12_RESOURCE_STATES after) {
    D3D12_RESOURCE_BARRIER barrier{};
    barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    barrier.Transition.pResource = resource;
    barrier.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    barrier.Transition.StateBefore = before;
    barrier.Transition.StateAfter = after;
    return barrier;
}
static D3D12_RESOURCE_BARRIER WriteBarrier(ID3D12Resource* resource) {
    D3D12_RESOURCE_BARRIER barrier{};
    barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
    barrier.UAV.pResource = resource;
    return barrier;
}

static ComPtr<ID3D12Resource> Texture(UINT width, UINT height, DXGI_FORMAT format, D3D12_RESOURCE_STATES state, D3D12_RESOURCE_FLAGS flags) {
    D3D12_HEAP_PROPERTIES heap{D3D12_HEAP_TYPE_DEFAULT};
    D3D12_RESOURCE_DESC desc{};
    desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    desc.Width = width; desc.Height = height; desc.DepthOrArraySize = 1; desc.MipLevels = 1;
    desc.Format = format; desc.SampleDesc.Count = 1; desc.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN; desc.Flags = flags;
    ComPtr<ID3D12Resource> resource;
    Check(g_device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, state, nullptr, IID_PPV_ARGS(&resource)), "Texture");
    return resource;
}
static ComPtr<ID3D12Resource> Buffer(UINT64 bytes, D3D12_HEAP_TYPE type, D3D12_RESOURCE_STATES state) {
    D3D12_HEAP_PROPERTIES heap{type};
    D3D12_RESOURCE_DESC desc{};
    desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    desc.Width = bytes; desc.Height = 1; desc.DepthOrArraySize = 1; desc.MipLevels = 1;
    desc.SampleDesc.Count = 1; desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    ComPtr<ID3D12Resource> resource;
    Check(g_device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, state, nullptr, IID_PPV_ARGS(&resource)), "Buffer");
    return resource;
}

static void CopyToTexture(ID3D12Resource* target, ID3D12Resource* source, UINT64 offset, DXGI_FORMAT format, UINT width, UINT height, UINT pitch) {
    D3D12_TEXTURE_COPY_LOCATION to{}, from{};
    to.pResource = target; to.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
    from.pResource = source; from.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
    from.PlacedFootprint.Offset = offset;
    from.PlacedFootprint.Footprint = {format, width, height, 1, pitch};
    g_list->CopyTextureRegion(&to, 0, 0, 0, &from, nullptr);
}

static HMODULE LoadCore() {
    if (HMODULE module = LoadLibraryW(L"_nvngx.dll")) return module;
    wchar_t windows[MAX_PATH]{};
    GetWindowsDirectoryW(windows, MAX_PATH);
    const std::wstring repository = std::wstring(windows) + L"\\System32\\DriverStore\\FileRepository";
    struct Candidate { std::wstring path; ULONGLONG stamp; };
    std::vector<Candidate> candidates;
    WIN32_FIND_DATAW found{};
    HANDLE search = FindFirstFileW((repository + L"\\nv*.inf_*").c_str(), &found);
    if (search != INVALID_HANDLE_VALUE) {
        do {
            const std::wstring path = repository + L"\\" + found.cFileName + L"\\_nvngx.dll";
            WIN32_FILE_ATTRIBUTE_DATA data{};
            if (GetFileAttributesExW(path.c_str(), GetFileExInfoStandard, &data))
                candidates.push_back({path, (ULONGLONG(data.ftLastWriteTime.dwHighDateTime) << 32) | data.ftLastWriteTime.dwLowDateTime});
        } while (FindNextFileW(search, &found));
        FindClose(search);
    }
    std::sort(candidates.begin(), candidates.end(), [](const Candidate& a, const Candidate& b) { return a.stamp > b.stamp; });
    for (const Candidate& candidate : candidates)
        if (HMODULE module = LoadLibraryW(candidate.path.c_str())) return module;
    return nullptr;
}

template <class T> static T Export(HMODULE module, const char* name) {
    auto symbol = reinterpret_cast<T>(GetProcAddress(module, name));
    if (!symbol) Fail("Missing export %s", name);
    return symbol;
}

struct Eye {
    ComPtr<ID3D12Resource> color, motion, depth, neural, upscaled;
    NGXHandle* nr = nullptr;
    NGXHandle* sr = nullptr;
};

static void SetDlss(Eye& eye, ID3D12Resource* color, UINT width, UINT height, UINT out_width, UINT out_height, int quality, bool reset) {
    SetUInt("CreationNodeMask", 1); SetUInt("VisibilityNodeMask", 1);
    SetUInt("Width", width); SetUInt("Height", height);
    SetUInt("OutWidth", out_width); SetUInt("OutHeight", out_height);
    SetUInt("ResourceWidth", width); SetUInt("ResourceHeight", height);
    SetUInt("ResourceOutWidth", out_width); SetUInt("ResourceOutHeight", out_height);
    SetUInt("PerfQualityValue", quality);
    constexpr unsigned kLowResMotion = 1u << 1, kInvertedDepth = 1u << 3;
    SetUInt("DLSS.Feature.Create.Flags", kLowResMotion | kInvertedDepth);
    SetUInt("DLSS.Enable.Output.Subrects", 0);
    for (const char* key : {"DLSS.Input.Color.Subrect.Base.X", "DLSS.Input.Color.Subrect.Base.Y", "DLSS.Input.Depth.Subrect.Base.X",
                            "DLSS.Input.Depth.Subrect.Base.Y", "DLSS.Input.MV.Subrect.Base.X", "DLSS.Input.MV.Subrect.Base.Y",
                            "DLSS.Output.Subrect.Base.X", "DLSS.Output.Subrect.Base.Y"}) SetUInt(key, 0);
    SetUInt("DLSS.Render.Subrect.Dimensions.Width", width);
    SetUInt("DLSS.Render.Subrect.Dimensions.Height", height);
    SetFloat("DLSS.Pre.Exposure", 1.f); SetFloat("DLSS.Exposure.Scale", 1.f);
    SetFloat("Jitter.Offset.X", 0.f); SetFloat("Jitter.Offset.Y", 0.f);
    SetFloat("Sharpness", 0.f); SetFloat("MV.Scale.X", 1.f); SetFloat("MV.Scale.Y", 1.f);
    SetUInt("Reset", reset);
    SetResource("Color", color); SetResource("MotionVectors", eye.motion.Get());
    SetResource("Depth", eye.depth.Get()); SetResource("Output", eye.upscaled.Get());
}

static void SetNeural(Eye& eye, ID3D12Resource* color, UINT color_w, UINT color_h, UINT guide_w, UINT guide_h, ID3D12Resource* output, int quality, bool reset) {
    SetUInt("DLSSNR.Width", color_w); SetUInt("DLSSNR.Height", color_h);
    SetUInt("DLSSNR.InputWidth", color_w); SetUInt("DLSSNR.InputHeight", color_h);
    SetUInt("DLSSNR.OutputWidth", color_w); SetUInt("DLSSNR.OutputHeight", color_h);
    SetUInt("DLSSNR.Output.Width", color_w); SetUInt("DLSSNR.Output.Height", color_h);
    SetUInt("PerfQualityValue", quality);
    SetUInt("DLSSNR.Enabled", 1); SetUInt("DLSSNR.Reset", reset);
    SetUInt("DLSSNR.Style", 0); SetUInt("DLSSNR.Hint.Render.Preset", 0); SetUInt("DLSSNR.Upscaling", 0);
    SetFloat("DLSSNR.Intensity", 1.f); SetFloat("DLSSNR.LocalToneStrength", 1.f);
    SetFloat("DLSSNR.LocalStructureStrength", 1.f); SetFloat("DLSSNR.GlobalToneStrength", 1.f);
    SetFloat("DLSSNR.SkinStructureStrength", 1.f);
    SetUInt("DLSSNR.UseAutoMask", 0); SetUInt("DLSSNR.UICorrection", 0); SetUInt("DLSSNR.DepthInverted", 1);
    SetFloat("DLSSNR.ScalingRatio", 1.f); SetFloat("DLSSNR.Scale", 1.f);
    SetFloat("DLSSNR.MVecScaleX", 1.f); SetFloat("DLSSNR.MVecScaleY", 1.f);
    SetPointer("DLSSNRComputeScalingRatioCallback", reinterpret_cast<void*>(&ScalingRatio));
    SetResource("DLSSNR.Color", color); SetResource("DLSSNR.MVec", eye.motion.Get());
    SetResource("DLSSNR.Depth", eye.depth.Get()); SetResource("DLSSNR.Output", output); SetResource("DLSSNR.Backbuffer", output);
    for (const char* key : {"DLSSNR.ColorSubrectBaseX", "DLSSNR.ColorSubrectBaseY", "DLSSNR.MVecSubrectBaseX", "DLSSNR.MVecSubrectBaseY",
                            "DLSSNR.DepthSubrectBaseX", "DLSSNR.DepthSubrectBaseY", "DLSSNR.OutputSubrectBaseX", "DLSSNR.OutputSubrectBaseY"}) SetUInt(key, 0);
    SetUInt("DLSSNR.ColorSubrectWidth", color_w); SetUInt("DLSSNR.ColorSubrectHeight", color_h);
    SetUInt("DLSSNR.MVecSubrectWidth", guide_w); SetUInt("DLSSNR.MVecSubrectHeight", guide_h);
    SetUInt("DLSSNR.DepthSubrectWidth", guide_w); SetUInt("DLSSNR.DepthSubrectHeight", guide_h);
    SetUInt("DLSSNR.OutputSubrectWidth", color_w); SetUInt("DLSSNR.OutputSubrectHeight", color_h);
}

int main(int argc, char** argv) {
    if (argc < 5) Fail("usage: nr_sr_probe <runtime dir> <width> <height> <nr|sr|nrsr|srnr> [frames] [eyes] [perf quality]");
    wchar_t runtime[MAX_PATH]{};
    MultiByteToWideChar(CP_UTF8, 0, argv[1], -1, runtime, MAX_PATH);
    const UINT width = std::atoi(argv[2]), height = std::atoi(argv[3]);
    const std::string mode = argv[4];
    const int frames = argc > 5 ? std::atoi(argv[5]) : 60, eyes = argc > 6 ? std::atoi(argv[6]) : 1;
    const int quality = argc > 7 ? std::atoi(argv[7]) : 0;
    const bool use_nr = mode.find("nr") != std::string::npos, use_sr = mode.find("sr") != std::string::npos;
    const bool sr_first = mode == "srnr";
    const UINT out_width = use_sr ? width * 2 : width, out_height = use_sr ? height * 2 : height;

    ComPtr<IDXGIFactory4> factory;
    Check(CreateDXGIFactory1(IID_PPV_ARGS(&factory)), "DXGI");
    ComPtr<IDXGIAdapter1> adapter;
    for (UINT i = 0; factory->EnumAdapters1(i, &adapter) != DXGI_ERROR_NOT_FOUND; ++i) {
        DXGI_ADAPTER_DESC1 desc{}; adapter->GetDesc1(&desc);
        if (desc.VendorId == 0x10DE && !(desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE)) { std::wprintf(L"gpu: %s\n", desc.Description); break; }
        adapter.Reset();
    }
    if (!adapter) Fail("No NVIDIA adapter");
    Check(D3D12CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&g_device)), "Device");
    D3D12_COMMAND_QUEUE_DESC queue{}; queue.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
    Check(g_device->CreateCommandQueue(&queue, IID_PPV_ARGS(&g_queue)), "Queue");
    Check(g_device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&g_allocator)), "Allocator");
    Check(g_device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, g_allocator.Get(), nullptr, IID_PPV_ARGS(&g_list)), "List");
    Check(g_device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&g_fence)), "Fence");

    HMODULE core = LoadCore();
    if (!core) Fail("_nvngx.dll not found");
    std::wstring root(runtime);
    HMODULE nr_module = LoadLibraryW((root + L"\\nvngx_dlssnr.dll").c_str());
    if (!nr_module) Fail("nvngx_dlssnr.dll: Win32 %lu", GetLastError());
    HMODULE shim = LoadLibraryW((root + L"\\caller\\nvngx.dll_comfy.dll").c_str());
    if (!shim) Fail("caller helper: Win32 %lu", GetLastError());

    auto init_project = Export<InitProjectFn>(core, "NVSDK_NGX_D3D12_Init_ProjectID");
    auto capability = Export<ParamsFn>(core, "NVSDK_NGX_D3D12_GetCapabilityParameters");
    g_core_create = Export<CreateFn>(core, "NVSDK_NGX_D3D12_CreateFeature");
    g_core_evaluate = Export<EvaluateFn>(core, "NVSDK_NGX_D3D12_EvaluateFeature");
    auto nr_init = Export<void*>(nr_module, "NVSDK_NGX_D3D12_Init_Ext");
    g_nr_create = Export<CreateFn>(nr_module, "NVSDK_NGX_D3D12_CreateFeature");
    g_nr_evaluate = Export<EvaluateFn>(nr_module, "NVSDK_NGX_D3D12_EvaluateFeature");
    auto shim_init = Export<ShimInitFn>(shim, "CyVR_CallInit");
    g_shim_create = Export<ShimCreateFn>(shim, "CyVR_CallCreate");
    g_shim_evaluate = Export<ShimEvaluateFn>(shim, "CyVR_CallEvaluate");

    const wchar_t* paths[1] = {runtime};
    NGXFeatureCommonInfo info{};
    info.Paths = {paths, 1};
    info.Logging = {NgxLog, NGX_LOG_ON, true};
    NGXResult result = init_project(PROJECT_ID, 0, "0.1", runtime, g_device.Get(), SDK_VERSION, &info);
    std::printf("Init_ProjectID -> 0x%08X\n", static_cast<unsigned>(result));
    if (result != NGX_SUCCESS) Fail("NGX core init failed");
    result = shim_init(reinterpret_cast<void*>(nr_init), APP_ID, runtime, g_device.Get(), SDK_VERSION, &info);
    std::printf("NR snippet init -> 0x%08X\n", static_cast<unsigned>(result));
    if (result != NGX_SUCCESS) Fail("NR snippet init failed");
    result = capability(&g_params);
    if (result != NGX_SUCCESS || !g_params) Fail("Capability parameters failed: 0x%08X", static_cast<unsigned>(result));
    std::fflush(stdout);

    const auto uav = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    const auto readable = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
    const UINT color_pitch = (width * 8 + 255) & ~255u, flat_pitch = (width * 4 + 255) & ~255u;
    const int variants = 4;
    auto color_upload = Buffer(UINT64(color_pitch) * height * variants, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
    auto flat_upload = Buffer(UINT64(flat_pitch) * height, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
    {
        // A soft moving subject over natural-looking grain: testing NR on flat colour would prove nothing.
        uint8_t* mapped = nullptr;
        Check(color_upload->Map(0, nullptr, reinterpret_cast<void**>(&mapped)), "Map");
        std::mt19937 random(7);
        std::uniform_real_distribution<float> grain(-.012f, .012f);
        auto half = [](float value) -> uint16_t {
            uint32_t bits; std::memcpy(&bits, &value, 4);
            const int exponent = int((bits >> 23) & 255) - 127 + 15;
            if (exponent <= 0) return 0;
            return uint16_t(((bits >> 16) & 0x8000) | (exponent << 10) | ((bits >> 13) & 1023));
        };
        for (int variant = 0; variant < variants; ++variant)
            for (UINT y = 0; y < height; ++y) {
                auto* row = reinterpret_cast<uint16_t*>(mapped + UINT64(color_pitch) * (height * variant + y));
                for (UINT x = 0; x < width; ++x) {
                    const float u = float(x) / width, v = float(y) / height;
                    const float cx = .35f + .08f * variant, cy = .5f;
                    const float disc = std::max(0.f, 1.f - 9.f * ((u - cx) * (u - cx) + (v - cy) * (v - cy)));
                    const float noise = grain(random);
                    row[x * 4] = half(.20f + .55f * disc * (1 - .5f * v) + .15f * u + noise);
                    row[x * 4 + 1] = half(.28f + .35f * disc + .10f * v + noise);
                    row[x * 4 + 2] = half(.36f + .20f * disc - .15f * u + noise);
                    row[x * 4 + 3] = half(1.f);
                }
            }
        color_upload->Unmap(0, nullptr);
        Check(flat_upload->Map(0, nullptr, reinterpret_cast<void**>(&mapped)), "Map");
        std::memset(mapped, 0, size_t(flat_pitch) * height);
        flat_upload->Unmap(0, nullptr);
    }

    std::vector<Eye> pool(eyes);
    for (Eye& eye : pool) {
        eye.color = Texture(width, height, DXGI_FORMAT_R16G16B16A16_FLOAT, readable, uav);
        eye.motion = Texture(width, height, DXGI_FORMAT_R16G16_FLOAT, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_FLAG_NONE);
        eye.depth = Texture(width, height, DXGI_FORMAT_R32_FLOAT, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_FLAG_NONE);
        CopyToTexture(eye.motion.Get(), flat_upload.Get(), 0, DXGI_FORMAT_R16G16_FLOAT, width, height, flat_pitch);
        CopyToTexture(eye.depth.Get(), flat_upload.Get(), 0, DXGI_FORMAT_R32_FLOAT, width, height, flat_pitch);
        const D3D12_RESOURCE_BARRIER ready[] = {Transition(eye.motion.Get(), D3D12_RESOURCE_STATE_COPY_DEST, readable),
                                                Transition(eye.depth.Get(), D3D12_RESOURCE_STATE_COPY_DEST, readable)};
        g_list->ResourceBarrier(2, ready);
        const bool neural_big = sr_first;
        if (use_nr) eye.neural = Texture(neural_big ? out_width : width, neural_big ? out_height : height, DXGI_FORMAT_R16G16B16A16_FLOAT, readable, uav);
        if (use_sr) eye.upscaled = Texture(out_width, out_height, DXGI_FORMAT_R16G16B16A16_FLOAT, readable, uav);
    }
    Submit();

    int created = 0;
    for (Eye& eye : pool) {
        ++created;
        if (use_sr) {
            SetDlss(eye, eye.color.Get(), width, height, out_width, out_height, quality, true);
            result = g_core_create(g_list.Get(), FEATURE_DLSS, g_params, &eye.sr);
            std::printf("eye %d CreateFeature(DLSS) -> 0x%08X\n", created, static_cast<unsigned>(result));
            if (result != NGX_SUCCESS) Fail("DLSS create failed");
            Submit();
        }
        if (use_nr) {
            if (sr_first) SetNeural(eye, eye.upscaled.Get(), out_width, out_height, width, height, eye.neural.Get(), NR_POSTPASS_QUALITY, true);
            else SetNeural(eye, eye.color.Get(), width, height, width, height, eye.neural.Get(), quality == 0 ? 2 : quality, true);
            result = g_shim_create(reinterpret_cast<void*>(g_nr_create), g_list.Get(), FEATURE_NR, g_params, &eye.nr);
            std::printf("eye %d CreateFeature(NR) -> 0x%08X\n", created, static_cast<unsigned>(result));
            if (result != NGX_SUCCESS) Fail("NR create failed");
            Submit();
        }
    }
    std::fflush(stdout);

    ComPtr<ID3D12QueryHeap> timestamps;
    D3D12_QUERY_HEAP_DESC heap{D3D12_QUERY_HEAP_TYPE_TIMESTAMP, 16};
    Check(g_device->CreateQueryHeap(&heap, IID_PPV_ARGS(&timestamps)), "Timestamps");
    auto query_readback = Buffer(16 * sizeof(UINT64), D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
    UINT64 ticks_per_second = 1;
    g_queue->GetTimestampFrequency(&ticks_per_second);

    std::vector<double> nr_ms, sr_ms, copy_ms, gpu_ms, wall_ms;
    for (int frame = 0; frame < frames; ++frame) {
        const auto started = std::chrono::steady_clock::now();
        const bool reset = frame == 0;
        UINT stamp = 0;
        auto mark = [&] { g_list->EndQuery(timestamps.Get(), D3D12_QUERY_TYPE_TIMESTAMP, stamp++); };
        mark();
        for (int index = 0; index < eyes; ++index) {
            Eye& eye = pool[index];
            auto in = Transition(eye.color.Get(), readable, D3D12_RESOURCE_STATE_COPY_DEST);
            g_list->ResourceBarrier(1, &in);
            CopyToTexture(eye.color.Get(), color_upload.Get(), UINT64(color_pitch) * height * ((frame + index * 2) % variants), DXGI_FORMAT_R16G16B16A16_FLOAT, width, height, color_pitch);
            auto out = Transition(eye.color.Get(), D3D12_RESOURCE_STATE_COPY_DEST, readable);
            g_list->ResourceBarrier(1, &out);
        }
        mark();
        for (Eye& eye : pool) {
            const auto write = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
            auto run_nr = [&](ID3D12Resource* color, UINT w, UINT h) {
                auto to_write = Transition(eye.neural.Get(), readable, write);
                g_list->ResourceBarrier(1, &to_write);
                SetNeural(eye, color, w, h, width, height, eye.neural.Get(), sr_first ? NR_POSTPASS_QUALITY : (quality == 0 ? 2 : quality), reset);
                result = g_shim_evaluate(reinterpret_cast<void*>(g_nr_evaluate), g_list.Get(), eye.nr, g_params, nullptr);
                if (result != NGX_SUCCESS) Fail("NR evaluate failed: 0x%08X", static_cast<unsigned>(result));
                const D3D12_RESOURCE_BARRIER done[] = {WriteBarrier(eye.neural.Get()), Transition(eye.neural.Get(), write, readable)};
                g_list->ResourceBarrier(2, done);
            };
            auto run_sr = [&](ID3D12Resource* color) {
                auto to_write = Transition(eye.upscaled.Get(), readable, write);
                g_list->ResourceBarrier(1, &to_write);
                SetDlss(eye, color, width, height, out_width, out_height, quality, reset);
                result = g_core_evaluate(g_list.Get(), eye.sr, g_params, nullptr);
                if (result != NGX_SUCCESS) Fail("DLSS evaluate failed: 0x%08X", static_cast<unsigned>(result));
                const D3D12_RESOURCE_BARRIER done[] = {WriteBarrier(eye.upscaled.Get()), Transition(eye.upscaled.Get(), write, readable)};
                g_list->ResourceBarrier(2, done);
            };
            mark();
            if (sr_first) { run_sr(eye.color.Get()); mark(); run_nr(eye.upscaled.Get(), out_width, out_height); }
            else if (use_nr && use_sr) { run_nr(eye.color.Get(), width, height); mark(); run_sr(eye.neural.Get()); }
            else if (use_nr) { run_nr(eye.color.Get(), width, height); mark(); }
            else { run_sr(eye.color.Get()); mark(); }
            mark();
        }
        g_list->ResolveQueryData(timestamps.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, stamp, query_readback.Get(), 0);
        Submit();
        const double wall = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
        UINT64* values = nullptr;
        D3D12_RANGE range{0, stamp * sizeof(UINT64)};
        Check(query_readback->Map(0, &range, reinterpret_cast<void**>(&values)), "Query map");
        auto ms = [&](UINT a, UINT b) { return double(values[b] - values[a]) * 1000. / ticks_per_second; };
        if (frame >= 4) {
            copy_ms.push_back(ms(0, 1));
            double first = 0, second = 0;
            for (int eye = 0; eye < eyes; ++eye) { first += ms(2 + eye * 3, 3 + eye * 3); second += ms(3 + eye * 3, 4 + eye * 3); }
            if (sr_first) { sr_ms.push_back(first); nr_ms.push_back(second); }
            else if (use_nr && use_sr) { nr_ms.push_back(first); sr_ms.push_back(second); }
            else if (use_nr) nr_ms.push_back(first);
            else sr_ms.push_back(first);
            gpu_ms.push_back(ms(0, stamp - 1));
            wall_ms.push_back(wall);
        }
        D3D12_RANGE none{0, 0};
        query_readback->Unmap(0, &none);
    }
    if (const char* dump = std::getenv("CYVR_DUMP")) {
        // Outside the timed loop: proves what the GPU produced, one raw RGBA16F file per eye.
        const UINT pitch = (out_width * 8 + 255) & ~255u;
        auto readback = Buffer(UINT64(pitch) * out_height, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
        for (int index = 0; index < eyes; ++index) {
            Eye& eye = pool[index];
            ID3D12Resource* final_image = (use_sr && !sr_first) ? eye.upscaled.Get() : eye.neural ? eye.neural.Get() : eye.upscaled.Get();
            auto to_copy = Transition(final_image, readable, D3D12_RESOURCE_STATE_COPY_SOURCE);
            g_list->ResourceBarrier(1, &to_copy);
            D3D12_TEXTURE_COPY_LOCATION to{}, from{};
            to.pResource = readback.Get(); to.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
            to.PlacedFootprint.Footprint = {DXGI_FORMAT_R16G16B16A16_FLOAT, out_width, out_height, 1, pitch};
            from.pResource = final_image; from.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
            g_list->CopyTextureRegion(&to, 0, 0, 0, &from, nullptr);
            auto back = Transition(final_image, D3D12_RESOURCE_STATE_COPY_SOURCE, readable);
            g_list->ResourceBarrier(1, &back);
            Submit();
            uint8_t* mapped = nullptr;
            Check(readback->Map(0, nullptr, reinterpret_cast<void**>(&mapped)), "Readback");
            FILE* file = std::fopen((std::string(dump) + "-eye" + std::to_string(index) + ".rgba16f").c_str(), "wb");
            if (!file) Fail("Cannot write dump");
            for (UINT y = 0; y < out_height; ++y) std::fwrite(mapped + UINT64(pitch) * y, 8, out_width, file);
            std::fclose(file);
            D3D12_RANGE none{0, 0};
            readback->Unmap(0, &none);
        }
    }
    auto median = [](std::vector<double> values) {
        if (values.empty()) return 0.;
        std::nth_element(values.begin(), values.begin() + values.size() / 2, values.end());
        return values[values.size() / 2];
    };
    std::printf("{\"mode\":\"%s\",\"in\":[%u,%u],\"out\":[%u,%u],\"eyes\":%d,\"frames\":%zu,\"nr_ms\":%.1f,\"sr_ms\":%.1f,\"copy_ms\":%.1f,\"gpu_ms\":%.1f,\"wall_ms\":%.1f,\"fps\":%.1f}\n",
                mode.c_str(), width, height, out_width, out_height, eyes, wall_ms.size(), median(nr_ms), median(sr_ms), median(copy_ms), median(gpu_ms), median(wall_ms), 1000. / median(wall_ms));
    return 0;
}
