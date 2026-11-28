// SPDX-License-Identifier: MIT
// NGX loading and parameter contract based on kos94ok/ComfyUI-DLSS5-NR-Linux. See native/THIRD_PARTY.md.
//
// Native video chain, one process and one GPU command list for both eyes:
//   NV12 on stdin -> RGBA16F per eye -> DLSS 5 NR / DLSS SR in chain order -> resize -> stereo NV12 on stdout
// Each eye keeps its own NGX features, so temporal history never crosses between eyes.
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <d3d12.h>
#include <d3dcompiler.h>
#include <dxgi1_4.h>
#include <wrl/client.h>

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "../third_party/nvOpticalFlowD3D12.h"

using Microsoft::WRL::ComPtr;
using NGXResult = int;
static constexpr NGXResult NGX_SUCCESS = 1;
static constexpr int FEATURE_DLSS = 1, FEATURE_NR = 18, NR_POSTPASS_QUALITY = 6, NR_QUALITY = 2, SDK_VERSION = 0x15;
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

[[noreturn]] static void Fail(const char* format, ...) {
    va_list args; va_start(args, format);
    std::vfprintf(stderr, format, args); va_end(args);
    std::fputc('\n', stderr); std::fflush(stderr);
    std::_Exit(1);
}
static void Check(HRESULT hr, const char* what) { if (FAILED(hr)) Fail("%s failed: 0x%08X", what, static_cast<unsigned>(hr)); }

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
static void __cdecl NgxLog(const char*, NGXLoggingLevel, int) {}

static void Submit() {
    Check(g_list->Close(), "Close");
    ID3D12CommandList* lists[] = {g_list.Get()};
    g_queue->ExecuteCommandLists(1, lists);
    Check(g_queue->Signal(g_fence.Get(), ++g_fence_value), "Signal");
    if (g_fence->GetCompletedValue() < g_fence_value) {
        HANDLE event = CreateEventW(nullptr, FALSE, FALSE, nullptr);
        g_fence->SetEventOnCompletion(g_fence_value, event);
        if (WaitForSingleObject(event, 120000) != WAIT_OBJECT_0) Fail("GPU work timed out");
        CloseHandle(event);
    }
    Check(g_device->GetDeviceRemovedReason(), "GPU device");
    Check(g_allocator->Reset(), "Allocator reset");
    Check(g_list->Reset(g_allocator.Get(), nullptr), "List reset");
}

static void WaitFor(UINT64 value) {
    if (g_fence->GetCompletedValue() >= value) return;
    HANDLE event = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    g_fence->SetEventOnCompletion(value, event);
    if (WaitForSingleObject(event, 120000) != WAIT_OBJECT_0) Fail("GPU work timed out");
    CloseHandle(event);
    Check(g_device->GetDeviceRemovedReason(), "GPU device");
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
    desc.Format = format; desc.SampleDesc.Count = 1; desc.Flags = flags;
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
static void CopyIn(ID3D12Resource* target, ID3D12Resource* source, UINT64 offset, DXGI_FORMAT format, UINT width, UINT height, UINT pitch) {
    D3D12_TEXTURE_COPY_LOCATION to{}, from{};
    to.pResource = target; to.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
    from.pResource = source; from.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
    from.PlacedFootprint.Offset = offset;
    from.PlacedFootprint.Footprint = {format, width, height, 1, pitch};
    g_list->CopyTextureRegion(&to, 0, 0, 0, &from, nullptr);
}
static void CopyOut(ID3D12Resource* target, UINT64 offset, ID3D12Resource* source, DXGI_FORMAT format, UINT width, UINT height, UINT pitch) {
    D3D12_TEXTURE_COPY_LOCATION to{}, from{};
    to.pResource = target; to.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
    to.PlacedFootprint.Offset = offset;
    to.PlacedFootprint.Footprint = {format, width, height, 1, pitch};
    from.pResource = source; from.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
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

// ---- compute passes -------------------------------------------------------
static const char* kShaders = R"hlsl(
cbuffer Constants : register(b0) { int2 source; int2 target; int2 size; float2 ratio; };
Texture2D<float4> InputA : register(t0);
Texture2D<float4> InputB : register(t1);
Texture2D<int4> FlowInput : register(t1);
RWTexture2D<float4> OutputA : register(u0);
RWTexture2D<float4> OutputB : register(u1);

// Limited-range BT.709 NV12 to the gamma-encoded RGB DLSS receives from a video source.
[numthreads(32, 32, 1)] void DecodeNV12(uint3 id : SV_DispatchThreadID) {
    int2 p = int2(id.xy); if (any(p >= size)) return;
    int2 s = p + source;
    float luma = (InputA.Load(int3(s, 0)).r * 255. - 16.) / 219.;
    int2 c = s >> 1; int2 next = c + (s & 1);
    float2 uv = (InputB.Load(int3(c, 0)).rg + InputB.Load(int3(next.x, c.y, 0)).rg
               + InputB.Load(int3(c.x, next.y, 0)).rg + InputB.Load(int3(next, 0)).rg) * .25;
    float cb = (uv.r * 255. - 128.) / 224., cr = (uv.g * 255. - 128.) / 224.;
    OutputA[p] = float4(saturate(float3(luma + 1.5748 * cr, luma - .1873 * cb - .4681 * cr, luma + 1.8556 * cb)), 1.);
}

float4 Cubic(float x) { float a = abs(x); float a2 = a * a, a3 = a2 * a; return a <= 1. ? 1.5 * a3 - 2.5 * a2 + 1. : a < 2. ? -.5 * a3 + 2.5 * a2 - 4. * a + 2. : 0.; }
[numthreads(32, 32, 1)] void Resize(uint3 id : SV_DispatchThreadID) {
    int2 p = int2(id.xy); if (any(p >= target)) return;
    float2 position = (float2(p) + .5) * ratio - .5;
    int2 base = int2(floor(position)); float2 f = position - float2(base);
    float3 color = 0.; float total = 0.;
    for (int y = -1; y <= 2; ++y) for (int x = -1; x <= 2; ++x) {
        float weight = Cubic(x - f.x).x * Cubic(y - f.y).x;
        color += InputA.Load(int3(clamp(base + int2(x, y), int2(0, 0), size - 1), 0)).rgb * weight;
        total += weight;
    }
    OutputA[p] = float4(saturate(color / total), 1.);
}

[numthreads(32, 32, 1)] void ResizeBilinear(uint3 id : SV_DispatchThreadID) {
    int2 p = int2(id.xy); if (any(p >= target)) return;
    float2 position = (float2(p) + .5) * ratio - .5;
    int2 base = int2(floor(position)); float2 f = position - float2(base);
    float3 color = 0.;
    for (int y = 0; y <= 1; ++y) for (int x = 0; x <= 1; ++x)
        color += InputA.Load(int3(clamp(base + int2(x, y), int2(0, 0), size - 1), 0)).rgb * (1. - abs(x - f.x)) * (1. - abs(y - f.y));
    OutputA[p] = float4(color, 1.);
}

float Lanczos(float x) { float a = abs(x); if (a < .0001) return 1.; if (a >= 3.) return 0.; float q = 3.14159265 * a; return 3. * sin(q) * sin(q / 3.) / (q * q); }
[numthreads(32, 32, 1)] void ResizeLanczos(uint3 id : SV_DispatchThreadID) {
    int2 p = int2(id.xy); if (any(p >= target)) return;
    float2 position = (float2(p) + .5) * ratio - .5;
    int2 base = int2(floor(position)); float2 f = position - float2(base);
    float wx[6], wy[6];
    for (int i = 0; i < 6; ++i) { wx[i] = Lanczos(i - 2 - f.x); wy[i] = Lanczos(i - 2 - f.y); }
    float3 color = 0.; float total = 0.;
    for (int y = 0; y < 6; ++y) for (int x = 0; x < 6; ++x) {
        float weight = wx[x] * wy[y];
        color += InputA.Load(int3(clamp(base + int2(x - 2, y - 2), int2(0, 0), size - 1), 0)).rgb * weight;
        total += weight;
    }
    OutputA[p] = float4(saturate(color / total), 1.);
}

// NVOFA only needs luma, and at low resolution it keeps real motion at a fraction of the cost.
[numthreads(32, 32, 1)] void FlowGray(uint3 id : SV_DispatchThreadID) {
    int2 p = int2(id.xy); if (any(p >= target)) return;
    float3 sum = 0.;
    for (int y = 0; y < 2; ++y) for (int x = 0; x < 2; ++x)
        sum += InputA.Load(int3(clamp(int2((float2(p) + float2(.25 + .5 * x, .25 + .5 * y)) * ratio), int2(0, 0), size - 1), 0)).rgb;
    OutputA[p] = dot(sum * .25, float3(.2126, .7152, .0722));
}

// S10.5 motion on the flow grid, bilinearly expanded to eye pixels. source.x is the grid; source.y 0 means no history.
[numthreads(32, 32, 1)] void FlowToMotion(uint3 id : SV_DispatchThreadID) {
    int2 p = int2(id.xy); if (any(p >= target)) return;
    if (source.y == 0) { OutputA[p] = 0.; return; }
    float2 cell = (float2(p) + .5) / (ratio * source.x) - .5;
    int2 base = int2(floor(cell)); float2 f = cell - float2(base);
    float2 a = lerp(float2(FlowInput.Load(int3(clamp(base, int2(0, 0), size - 1), 0)).xy), float2(FlowInput.Load(int3(clamp(base + int2(1, 0), int2(0, 0), size - 1), 0)).xy), f.x);
    float2 b = lerp(float2(FlowInput.Load(int3(clamp(base + int2(0, 1), int2(0, 0), size - 1), 0)).xy), float2(FlowInput.Load(int3(clamp(base + int2(1, 1), int2(0, 0), size - 1), 0)).xy), f.x);
    OutputA[p] = float4(lerp(a, b, f.y) / 32. * ratio, 0., 0.);
}

// Preset intensity: InputA is the image before ReShade, OutputA its result. ratio.x is the mix.
[numthreads(32, 32, 1)] void MixColor(uint3 id : SV_DispatchThreadID) {
    int2 p = int2(id.xy); if (any(p >= size)) return;
    OutputA[p] = lerp(InputA.Load(int3(p, 0)), OutputA[p], ratio.x);
}

float3 ToYCC(float3 rgb) { return float3(.2126 * rgb.r + .7152 * rgb.g + .0722 * rgb.b, (rgb.b - (.2126 * rgb.r + .7152 * rgb.g + .0722 * rgb.b)) / 1.8556, (rgb.r - (.2126 * rgb.r + .7152 * rgb.g + .0722 * rgb.b)) / 1.5748); }
[numthreads(32, 32, 1)] void PackNV12(uint3 id : SV_DispatchThreadID) {
    int2 p = int2(id.xy); if (any(p >= size)) return;
    float3 rgb = saturate(InputA.Load(int3(p, 0)).rgb);
    int2 at = p + target;
    OutputA[at] = (16. + 219. * ToYCC(rgb).x) / 255.;
    if (((p.x | p.y) & 1) == 0) {
        float3 sum = saturate(rgb + InputA.Load(int3(p + int2(1, 0), 0)).rgb + InputA.Load(int3(p + int2(0, 1), 0)).rgb + InputA.Load(int3(p + int2(1, 1), 0)).rgb) ;
        float3 mean = (rgb + InputA.Load(int3(p + int2(1, 0), 0)).rgb + InputA.Load(int3(p + int2(0, 1), 0)).rgb + InputA.Load(int3(p + int2(1, 1), 0)).rgb) * .25;
        float3 ycc = ToYCC(saturate(mean));
        OutputB[at >> 1] = float4((128. + 224. * ycc.y) / 255., (128. + 224. * ycc.z) / 255., 0., 0.);
    }
}
)hlsl";

struct Constants { int source[2], target[2], size[2]; float ratio[2]; };

class Passes {
  public:
    void Create() {
        D3D12_DESCRIPTOR_RANGE ranges[2]{};
        ranges[0] = {D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 2, 0, 0, 0};
        ranges[1] = {D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 2, 0, 0, 2};
        D3D12_ROOT_PARAMETER parameters[2]{};
        parameters[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
        parameters[0].Constants.Num32BitValues = sizeof(Constants) / 4;
        parameters[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
        parameters[1].DescriptorTable = {2, ranges};
        D3D12_ROOT_SIGNATURE_DESC desc{2, parameters};
        ComPtr<ID3DBlob> blob, errors;
        Check(D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &blob, &errors), "Root signature");
        Check(g_device->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(), IID_PPV_ARGS(&root_)), "Root signature");
        for (const char* entry : {"DecodeNV12", "Resize", "ResizeBilinear", "ResizeLanczos", "PackNV12", "FlowGray", "FlowToMotion", "MixColor"}) {
            ComPtr<ID3DBlob> code;
            if (FAILED(D3DCompile(kShaders, std::strlen(kShaders), nullptr, nullptr, nullptr, entry, "cs_5_0", D3DCOMPILE_OPTIMIZATION_LEVEL3, 0, &code, &errors)))
                Fail("Shader %s: %s", entry, errors ? static_cast<const char*>(errors->GetBufferPointer()) : "unknown");
            D3D12_COMPUTE_PIPELINE_STATE_DESC state{};
            state.pRootSignature = root_.Get();
            state.CS = {code->GetBufferPointer(), code->GetBufferSize()};
            Check(g_device->CreateComputePipelineState(&state, IID_PPV_ARGS(&pipelines_[entry])), "Pipeline");
        }
        D3D12_DESCRIPTOR_HEAP_DESC heap{D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, kSlots, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE};
        Check(g_device->CreateDescriptorHeap(&heap, IID_PPV_ARGS(&heap_)), "Descriptors");
        stride_ = g_device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    }
    void Dispatch(const char* entry, const Constants& constants, UINT width, UINT height, ID3D12Resource* a, DXGI_FORMAT a_format,
                  ID3D12Resource* b, DXGI_FORMAT b_format, ID3D12Resource* out_a, DXGI_FORMAT out_a_format, ID3D12Resource* out_b, DXGI_FORMAT out_b_format) {
        const UINT slot = next_; next_ = (next_ + 4) % kSlots;
        auto handle = [&](UINT index) { auto cpu = heap_->GetCPUDescriptorHandleForHeapStart(); cpu.ptr += SIZE_T(slot + index) * stride_; return cpu; };
        auto srv = [&](UINT index, ID3D12Resource* resource, DXGI_FORMAT format) {
            D3D12_SHADER_RESOURCE_VIEW_DESC view{};
            view.Format = format; view.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
            view.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING; view.Texture2D.MipLevels = 1;
            g_device->CreateShaderResourceView(resource, &view, handle(index));
        };
        auto uav = [&](UINT index, ID3D12Resource* resource, DXGI_FORMAT format) {
            D3D12_UNORDERED_ACCESS_VIEW_DESC view{};
            view.Format = format; view.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
            g_device->CreateUnorderedAccessView(resource, nullptr, &view, handle(index));
        };
        srv(0, a, a_format); srv(1, b ? b : a, b ? b_format : a_format);
        uav(2, out_a, out_a_format); uav(3, out_b ? out_b : out_a, out_b ? out_b_format : out_a_format);
        ID3D12DescriptorHeap* heaps[] = {heap_.Get()};
        // NGX binds its own heaps inside each evaluation, so restore everything here.
        g_list->SetDescriptorHeaps(1, heaps);
        g_list->SetComputeRootSignature(root_.Get());
        g_list->SetPipelineState(pipelines_[entry].Get());
        g_list->SetComputeRoot32BitConstants(0, sizeof(Constants) / 4, &constants, 0);
        auto gpu = heap_->GetGPUDescriptorHandleForHeapStart();
        gpu.ptr += UINT64(slot) * stride_;
        g_list->SetComputeRootDescriptorTable(1, gpu);
        g_list->Dispatch((width + 31) / 32, (height + 31) / 32, 1);
    }

  private:
    static constexpr UINT kSlots = 256;
    ComPtr<ID3D12RootSignature> root_;
    std::map<std::string, ComPtr<ID3D12PipelineState>> pipelines_;
    ComPtr<ID3D12DescriptorHeap> heap_;
    UINT stride_ = 0, next_ = 0;
};

static const auto kReadable = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
static const auto kWrite = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
static const auto kRgba = DXGI_FORMAT_R16G16B16A16_FLOAT;

#include "fx_chain.hpp"

// ---- optical flow ---------------------------------------------------------------
// One NVOFA session serves both eyes. Each eye keeps its own two grey frames, so
// motion is only ever measured inside that eye.
class OpticalFlow {
  public:
    struct Eye {
        ComPtr<ID3D12Resource> gray[2], flow;
        NvOFGPUBufferHandle gray_handle[2]{}, flow_handle = nullptr;
    };
    bool Create(UINT eyes, UINT eye_width, UINT eye_height, UINT flow_height, NV_OF_PERF_LEVEL level) {
        height_ = (flow_height + 1) & ~1u;
        width_ = (UINT(double(eye_width) * height_ / eye_height + .5) + 1) & ~1u;
        HMODULE module = LoadLibraryW(L"nvofapi64.dll");
        if (!module) { std::fprintf(stderr, "nvofapi64.dll unavailable\n"); return false; }
        using CreateFn = NV_OF_STATUS(NVOFAPI*)(uint32_t, NV_OF_D3D12_API_FUNCTION_LIST*);
        auto create = reinterpret_cast<CreateFn>(GetProcAddress(module, "NvOFAPICreateInstanceD3D12"));
        if (!create || create(NV_OF_API_VERSION, &api_) != NV_OF_SUCCESS) { std::fprintf(stderr, "NVOF API unavailable\n"); return false; }
        if (api_.nvCreateOpticalFlowD3D12(g_device.Get(), &session_) != NV_OF_SUCCESS) { std::fprintf(stderr, "NVOF session failed\n"); return false; }
        uint32_t count = 0;
        std::vector<uint32_t> grids;
        if (api_.nvOFGetCaps(session_, NV_OF_CAPS_SUPPORTED_OUTPUT_GRID_SIZES, nullptr, &count) == NV_OF_SUCCESS && count) {
            grids.resize(count);
            api_.nvOFGetCaps(session_, NV_OF_CAPS_SUPPORTED_OUTPUT_GRID_SIZES, grids.data(), &count);
        }
        grid_ = std::find(grids.begin(), grids.end(), 1u) != grids.end() ? 1u : std::find(grids.begin(), grids.end(), 2u) != grids.end() ? 2u : 4u;
        NV_OF_INIT_PARAMS init{};
        init.width = width_; init.height = height_;
        init.outGridSize = static_cast<NV_OF_OUTPUT_VECTOR_GRID_SIZE>(grid_);
        init.hintGridSize = NV_OF_HINT_VECTOR_GRID_SIZE_UNDEFINED;
        init.mode = NV_OF_MODE_OPTICALFLOW;
        init.perfLevel = level;
        init.predDirection = NV_OF_PRED_DIRECTION_FORWARD;
        init.inputBufferFormat = NV_OF_BUFFER_FORMAT_GRAYSCALE8;
        const NV_OF_STATUS status = api_.nvOFInit(session_, &init);
        if (status != NV_OF_SUCCESS) { std::fprintf(stderr, "NVOF init failed: %d\n", int(status)); return false; }
        Check(g_device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&input_fence_)), "Flow fence");
        Check(g_device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&output_fence_)), "Flow fence");
        Check(g_device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&register_fence_)), "Flow fence");
        eyes_.resize(eyes);
        for (Eye& eye : eyes_) {
            for (auto& gray : eye.gray) gray = Texture(width_, height_, DXGI_FORMAT_R8_UNORM, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
            eye.flow = Texture((width_ + grid_ - 1) / grid_, (height_ + grid_ - 1) / grid_, DXGI_FORMAT_R16G16_SINT, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_FLAG_NONE);
            if (!Register(eye.gray[0].Get(), eye.gray_handle[0]) || !Register(eye.gray[1].Get(), eye.gray_handle[1]) || !Register(eye.flow.Get(), eye.flow_handle)) return false;
        }
        std::fprintf(stderr, "flow %ux%u grid %u\n", width_, height_, grid_);
        return true;
    }
    Eye& At(int eye) { return eyes_[eye]; }
    UINT Width() const { return width_; }
    UINT Height() const { return height_; }
    UINT Grid() const { return grid_; }
    UINT Current() const { return current_; }
    void Swap() { current_ ^= 1; }
    // Runs after the grey frames are submitted; the command list that uses the motion waits on the returned value.
    void Execute(UINT64 ready_value, bool reset) {
        Check(g_queue->Signal(input_fence_.Get(), ready_value), "Flow signal");
        for (Eye& eye : eyes_) {
            NV_OF_FENCE_POINT wait{input_fence_.Get(), ready_value};
            NV_OF_EXECUTE_INPUT_PARAMS_D3D12 input{};
            input.inputFrame = eye.gray_handle[current_];
            input.referenceFrame = eye.gray_handle[current_ ^ 1];
            input.disableTemporalHints = reset ? NV_OF_TRUE : NV_OF_FALSE;
            input.numFencePoints = 1;
            input.fencePoint = &wait;
            NV_OF_FENCE_POINT done{output_fence_.Get(), ++output_value_};
            NV_OF_EXECUTE_OUTPUT_PARAMS_D3D12 output{};
            output.outputBuffer = eye.flow_handle;
            output.fencePoint = &done;
            const NV_OF_STATUS status = api_.nvOFExecuteD3D12(session_, &input, &output);
            if (status != NV_OF_SUCCESS) Fail("NVOF execute failed: %d", int(status));
        }
        Check(g_queue->Wait(output_fence_.Get(), output_value_), "Flow wait");
    }

  private:
    bool Register(ID3D12Resource* resource, NvOFGPUBufferHandle& handle) {
        NV_OF_REGISTER_RESOURCE_PARAMS_D3D12 params{};
        params.resource = resource;
        params.hOFGpuBuffer = &handle;
        params.inputFencePoint = {register_fence_.Get(), register_value_};
        params.outputFencePoint = {register_fence_.Get(), ++register_value_};
        const NV_OF_STATUS status = api_.nvOFRegisterResourceD3D12(session_, &params);
        if (status != NV_OF_SUCCESS) { std::fprintf(stderr, "NVOF register failed: %d\n", int(status)); return false; }
        HANDLE event = CreateEventW(nullptr, FALSE, FALSE, nullptr);
        register_fence_->SetEventOnCompletion(register_value_, event);
        WaitForSingleObject(event, 10000);
        CloseHandle(event);
        return true;
    }
    NV_OF_D3D12_API_FUNCTION_LIST api_{};
    NvOFHandle session_ = nullptr;
    ComPtr<ID3D12Fence> input_fence_, output_fence_, register_fence_;
    UINT64 output_value_ = 0, register_value_ = 0;
    std::vector<Eye> eyes_;
    UINT width_ = 0, height_ = 0, grid_ = 1, current_ = 0;
};

class SlotQueue {
  public:
    explicit SlotQueue(size_t) {}
    void Push(int value) { std::lock_guard lock(mutex_); items_.push_back(value); changed_.notify_all(); }
    bool Pop(int& value) {
        std::unique_lock lock(mutex_);
        changed_.wait(lock, [&] { return !items_.empty() || closed_; });
        if (items_.empty()) return false;
        value = items_.front(); items_.pop_front();
        return true;
    }
    void Close() { std::lock_guard lock(mutex_); closed_ = true; changed_.notify_all(); }

  private:
    std::mutex mutex_;
    std::condition_variable changed_;
    std::deque<int> items_;
    bool closed_ = false;
};

// ---- pipe transport ---------------------------------------------------------
class FrameQueue {
  public:
    explicit FrameQueue(size_t capacity) : capacity_(capacity) {}
    bool Push(std::vector<uint8_t>&& frame) {
        std::unique_lock lock(mutex_);
        changed_.wait(lock, [&] { return items_.size() < capacity_; });
        items_.push_back(std::move(frame)); changed_.notify_all();
        return true;
    }
    bool Pop(std::vector<uint8_t>& frame) {
        std::unique_lock lock(mutex_);
        changed_.wait(lock, [&] { return !items_.empty() || closed_; });
        if (items_.empty()) return false;
        frame = std::move(items_.front()); items_.pop_front(); changed_.notify_all();
        return true;
    }
    void Close() { std::lock_guard lock(mutex_); closed_ = true; changed_.notify_all(); }

  private:
    std::mutex mutex_;
    std::condition_variable changed_;
    std::deque<std::vector<uint8_t>> items_;
    size_t capacity_;
    bool closed_ = false;
};
static bool ReadAll(HANDLE file, uint8_t* data, size_t bytes) {
    while (bytes) {
        DWORD got = 0;
        if (!ReadFile(file, data, DWORD(std::min<size_t>(bytes, 1u << 30)), &got, nullptr) || !got) return false;
        data += got; bytes -= got;
    }
    return true;
}
static bool WriteAll(HANDLE file, const uint8_t* data, size_t bytes) {
    while (bytes) {
        DWORD put = 0;
        if (!WriteFile(file, data, DWORD(std::min<size_t>(bytes, 1u << 30)), &put, nullptr) || !put) return false;
        data += put; bytes -= put;
    }
    return true;
}

// ---- chain --------------------------------------------------------------------
struct Options {
    std::wstring runtime;
    UINT width = 0, height = 0, eye_width = 0, eye_height = 0, target_width = 0, target_height = 0, sr_width = 0, sr_height = 0;
    int columns = 1, rows = 1, skip = 0, sr_quality = 2, style = 0, flow_height = 360, flow_level = 10;
    bool swap = false;
    float strength = 1.f, flow_scale = 1.f;
    std::vector<std::string> chain;
    UINT scale_width = 0, scale_height = 0;
    const char* resize_pass = "Resize";
    std::wstring reshade_preset, reshade_shaders, reshade_textures;
    float reshade_mix = 1.f;
};

struct Eye {
    ComPtr<ID3D12Resource> color, motion, depth, neural, upscaled, chained, scaled;
    NGXHandle* nr = nullptr;
    NGXHandle* sr = nullptr;
    fx::Chain reshade;
};

static void SetDlss(Eye& eye, const Options& o, ID3D12Resource* color, UINT width, UINT height, bool reset) {
    SetUInt("CreationNodeMask", 1); SetUInt("VisibilityNodeMask", 1);
    SetUInt("Width", width); SetUInt("Height", height);
    SetUInt("OutWidth", o.sr_width); SetUInt("OutHeight", o.sr_height);
    SetUInt("ResourceWidth", width); SetUInt("ResourceHeight", height);
    SetUInt("ResourceOutWidth", o.sr_width); SetUInt("ResourceOutHeight", o.sr_height);
    SetUInt("PerfQualityValue", o.sr_quality);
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
    SetFloat("Sharpness", 0.f); SetFloat("MV.Scale.X", o.flow_scale); SetFloat("MV.Scale.Y", o.flow_scale);
    SetUInt("Reset", reset);
    SetResource("Color", color); SetResource("MotionVectors", eye.motion.Get());
    SetResource("Depth", eye.depth.Get()); SetResource("Output", eye.upscaled.Get());
}
static void SetNeural(Eye& eye, const Options& o, ID3D12Resource* color, UINT width, UINT height, int quality, bool reset) {
    SetUInt("DLSSNR.Width", width); SetUInt("DLSSNR.Height", height);
    SetUInt("DLSSNR.InputWidth", width); SetUInt("DLSSNR.InputHeight", height);
    SetUInt("DLSSNR.OutputWidth", width); SetUInt("DLSSNR.OutputHeight", height);
    SetUInt("DLSSNR.Output.Width", width); SetUInt("DLSSNR.Output.Height", height);
    SetUInt("PerfQualityValue", quality);
    SetUInt("DLSSNR.Enabled", 1); SetUInt("DLSSNR.Reset", reset);
    SetUInt("DLSSNR.Style", o.style); SetUInt("DLSSNR.Hint.Render.Preset", 0); SetUInt("DLSSNR.Upscaling", 0);
    SetFloat("DLSSNR.Intensity", o.strength); SetFloat("DLSSNR.LocalToneStrength", 1.f);
    SetFloat("DLSSNR.LocalStructureStrength", 1.f); SetFloat("DLSSNR.GlobalToneStrength", 1.f);
    SetFloat("DLSSNR.SkinStructureStrength", 1.f);
    SetUInt("DLSSNR.UseAutoMask", 0); SetUInt("DLSSNR.UICorrection", 0); SetUInt("DLSSNR.DepthInverted", 1);
    SetFloat("DLSSNR.ScalingRatio", 1.f); SetFloat("DLSSNR.Scale", 1.f);
    SetFloat("DLSSNR.MVecScaleX", o.flow_scale); SetFloat("DLSSNR.MVecScaleY", o.flow_scale);
    SetPointer("DLSSNRComputeScalingRatioCallback", reinterpret_cast<void*>(&ScalingRatio));
    SetResource("DLSSNR.Color", color); SetResource("DLSSNR.MVec", eye.motion.Get());
    SetResource("DLSSNR.Depth", eye.depth.Get()); SetResource("DLSSNR.Output", eye.neural.Get());
    SetResource("DLSSNR.Backbuffer", eye.neural.Get());
    for (const char* key : {"DLSSNR.ColorSubrectBaseX", "DLSSNR.ColorSubrectBaseY", "DLSSNR.MVecSubrectBaseX", "DLSSNR.MVecSubrectBaseY",
                            "DLSSNR.DepthSubrectBaseX", "DLSSNR.DepthSubrectBaseY", "DLSSNR.OutputSubrectBaseX", "DLSSNR.OutputSubrectBaseY"}) SetUInt(key, 0);
    SetUInt("DLSSNR.ColorSubrectWidth", width); SetUInt("DLSSNR.ColorSubrectHeight", height);
    SetUInt("DLSSNR.MVecSubrectWidth", o.eye_width); SetUInt("DLSSNR.MVecSubrectHeight", o.eye_height);
    SetUInt("DLSSNR.DepthSubrectWidth", o.eye_width); SetUInt("DLSSNR.DepthSubrectHeight", o.eye_height);
    SetUInt("DLSSNR.OutputSubrectWidth", width); SetUInt("DLSSNR.OutputSubrectHeight", height);
}

static Options Parse(int argc, wchar_t** argv) {
    Options o;
    std::map<std::wstring, std::wstring> values;
    for (int i = 1; i + 1 < argc; i += 2) values[argv[i]] = argv[i + 1];
    auto number = [&](const wchar_t* key, int fallback) { auto it = values.find(key); return it == values.end() ? fallback : _wtoi(it->second.c_str()); };
    o.runtime = values[L"--runtime"];
    o.width = number(L"--width", 0); o.height = number(L"--height", 0);
    o.columns = number(L"--columns", 1); o.rows = number(L"--rows", 1);
    o.eye_width = o.width / o.columns; o.eye_height = o.height / o.rows;
    o.target_width = number(L"--target-width", o.eye_width); o.target_height = number(L"--target-height", o.eye_height);
    o.sr_width = number(L"--sr-width", o.eye_width); o.sr_height = number(L"--sr-height", o.eye_height);
    o.sr_quality = number(L"--sr-quality", 2); o.skip = number(L"--skip", 0); o.style = number(L"--style", 0);
    o.swap = number(L"--swap", 0) != 0;
    o.flow_height = number(L"--flow-height", 360); o.flow_level = number(L"--flow-level", 10);
    if (values.count(L"--strength")) o.strength = float(_wtof(values[L"--strength"].c_str()));
    if (values.count(L"--flow-scale")) o.flow_scale = float(_wtof(values[L"--flow-scale"].c_str()));
    o.scale_width = number(L"--scale-width", o.target_width); o.scale_height = number(L"--scale-height", o.target_height);
    if (values[L"--scale-filter"] == L"bilinear") o.resize_pass = "ResizeBilinear";
    else if (values[L"--scale-filter"] == L"lanczos") o.resize_pass = "ResizeLanczos";
    o.reshade_preset = values[L"--reshade-preset"]; o.reshade_shaders = values[L"--reshade-shaders"]; o.reshade_textures = values[L"--reshade-textures"];
    if (values.count(L"--reshade-mix")) o.reshade_mix = float(_wtof(values[L"--reshade-mix"].c_str()));
    std::wstring chain = values[L"--chain"], token;
    for (wchar_t c : chain + L",") {
        if (c == L',') { if (!token.empty()) o.chain.emplace_back(token.begin(), token.end()); token.clear(); }
        else token += c;
    }
    if (o.runtime.empty() || !o.width || !o.height) Fail("--runtime, --width and --height are required");
    return o;
}

int wmain(int argc, wchar_t** argv) {
    if (argc >= 3 && std::wstring(argv[1]) == L"--describe") {
        fx::Describe(argv[2], fx::SearchPaths(argc > 3 ? argv[3] : L""));
        return 0;
    }
    const Options o = Parse(argc, argv);
    CoInitializeEx(nullptr, COINIT_MULTITHREADED);
    const bool use_nr = std::count(o.chain.begin(), o.chain.end(), "nr") > 0, use_sr = std::count(o.chain.begin(), o.chain.end(), "sr") > 0;
    const int eyes = o.columns * o.rows;
    const UINT packed_width = o.target_width * o.columns, packed_height = o.target_height * o.rows;

    ComPtr<IDXGIFactory4> factory;
    Check(CreateDXGIFactory1(IID_PPV_ARGS(&factory)), "DXGI");
    ComPtr<IDXGIAdapter1> adapter;
    for (UINT i = 0; factory->EnumAdapters1(i, &adapter) != DXGI_ERROR_NOT_FOUND; ++i) {
        DXGI_ADAPTER_DESC1 desc{}; adapter->GetDesc1(&desc);
        if (desc.VendorId == 0x10DE && !(desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE)) break;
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
    HMODULE nr_module = nullptr, shim = nullptr;
    void* nr_init = nullptr; CreateFn nr_create = nullptr; EvaluateFn nr_evaluate = nullptr;
    ShimInitFn shim_init = nullptr; ShimCreateFn shim_create = nullptr; ShimEvaluateFn shim_evaluate = nullptr;
    if (use_nr) {
        nr_module = LoadLibraryW((o.runtime + L"\\nvngx_dlssnr.dll").c_str());
        if (!nr_module) Fail("nvngx_dlssnr.dll: Win32 %lu", GetLastError());
        shim = LoadLibraryW((o.runtime + L"\\caller\\nvngx.dll_comfy.dll").c_str());
        if (!shim) Fail("caller helper: Win32 %lu", GetLastError());
        nr_init = reinterpret_cast<void*>(Export<FARPROC>(nr_module, "NVSDK_NGX_D3D12_Init_Ext"));
        nr_create = Export<CreateFn>(nr_module, "NVSDK_NGX_D3D12_CreateFeature");
        nr_evaluate = Export<EvaluateFn>(nr_module, "NVSDK_NGX_D3D12_EvaluateFeature");
        shim_init = Export<ShimInitFn>(shim, "CyVR_CallInit");
        shim_create = Export<ShimCreateFn>(shim, "CyVR_CallCreate");
        shim_evaluate = Export<ShimEvaluateFn>(shim, "CyVR_CallEvaluate");
    }
    auto init_project = Export<InitProjectFn>(core, "NVSDK_NGX_D3D12_Init_ProjectID");
    auto capability = Export<ParamsFn>(core, "NVSDK_NGX_D3D12_GetCapabilityParameters");
    auto core_create = Export<CreateFn>(core, "NVSDK_NGX_D3D12_CreateFeature");
    auto core_evaluate = Export<EvaluateFn>(core, "NVSDK_NGX_D3D12_EvaluateFeature");

    const wchar_t* paths[1] = {o.runtime.c_str()};
    NGXFeatureCommonInfo info{};
    info.Paths = {paths, 1};
    info.Logging = {NgxLog, NGX_LOG_ON, true};
    NGXResult result = init_project(PROJECT_ID, 0, "0.1", o.runtime.c_str(), g_device.Get(), SDK_VERSION, &info);
    if (result != NGX_SUCCESS) Fail("NGX core init failed: 0x%08X", static_cast<unsigned>(result));
    if (use_nr) {
        result = shim_init(nr_init, APP_ID, o.runtime.c_str(), g_device.Get(), SDK_VERSION, &info);
        if (result != NGX_SUCCESS) Fail("NR init failed: 0x%08X", static_cast<unsigned>(result));
    }
    result = capability(&g_params);
    if (result != NGX_SUCCESS || !g_params) Fail("NGX parameters failed: 0x%08X", static_cast<unsigned>(result));

    Passes passes;
    passes.Create();
    const auto uav = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    const UINT luma_pitch = (o.width + 255) & ~255u, chroma_pitch = luma_pitch;
    const UINT64 chroma_offset = (UINT64(luma_pitch) * o.height + 511) & ~UINT64(511);
    auto source_luma = Texture(o.width, o.height, DXGI_FORMAT_R8_UNORM, kReadable, D3D12_RESOURCE_FLAG_NONE);
    auto source_chroma = Texture(o.width / 2, o.height / 2, DXGI_FORMAT_R8G8_UNORM, kReadable, D3D12_RESOURCE_FLAG_NONE);
    auto out_luma = Texture(packed_width, packed_height, DXGI_FORMAT_R8_UNORM, kWrite, uav);
    auto out_chroma = Texture(packed_width / 2, packed_height / 2, DXGI_FORMAT_R8G8_UNORM, kWrite, uav);
    const UINT out_luma_pitch = (packed_width + 255) & ~255u, out_chroma_pitch = out_luma_pitch;
    const UINT64 out_chroma_offset = (UINT64(out_luma_pitch) * packed_height + 511) & ~UINT64(511);
    // Frames in flight: the CPU prepares the next image while the GPU works on this one.
    struct Slot {
        ComPtr<ID3D12CommandAllocator> allocator;
        ComPtr<ID3D12Resource> upload, readback;
        uint8_t* upload_memory = nullptr;
        UINT64 fence = 0;
    };
    constexpr int kSlots = 3;
    Slot slots[kSlots];
    for (Slot& slot : slots) {
        Check(g_device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&slot.allocator)), "Allocator");
        slot.upload = Buffer(chroma_offset + UINT64(chroma_pitch) * (o.height / 2), D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
        Check(slot.upload->Map(0, nullptr, reinterpret_cast<void**>(&slot.upload_memory)), "Upload map");
        slot.readback = Buffer(out_chroma_offset + UINT64(out_chroma_pitch) * (packed_height / 2), D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
    }

    const UINT flat_pitch = (o.eye_width * 4 + 255) & ~255u;
    auto flat = Buffer(UINT64(flat_pitch) * o.eye_height, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
    {
        void* mapped = nullptr;
        Check(flat->Map(0, nullptr, &mapped), "Map");
        std::memset(mapped, 0, size_t(flat_pitch) * o.eye_height);
        flat->Unmap(0, nullptr);
    }
    // Walk the chain once: every later stage is built for the size it will really receive.
    UINT final_width = o.eye_width, final_height = o.eye_height, reshade_width = 0, reshade_height = 0;
    const bool use_chain_scale = std::count(o.chain.begin(), o.chain.end(), "scale") > 0;
    const bool use_reshade = std::count(o.chain.begin(), o.chain.end(), "reshade") > 0;
    for (const std::string& stage : o.chain) {
        if (stage == "sr") { final_width = o.sr_width; final_height = o.sr_height; }
        else if (stage == "scale") { final_width = o.scale_width; final_height = o.scale_height; }
        else if (stage == "reshade") { reshade_width = final_width; reshade_height = final_height; }
    }
    const bool resize = final_width != o.target_width || final_height != o.target_height;
    std::vector<Eye> pool(eyes);
    for (Eye& eye : pool) {
        eye.color = Texture(o.eye_width, o.eye_height, kRgba, kReadable, uav);
        eye.motion = Texture(o.eye_width, o.eye_height, DXGI_FORMAT_R16G16_FLOAT, D3D12_RESOURCE_STATE_COPY_DEST, uav);
        eye.depth = Texture(o.eye_width, o.eye_height, DXGI_FORMAT_R32_FLOAT, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_FLAG_NONE);
        CopyIn(eye.motion.Get(), flat.Get(), 0, DXGI_FORMAT_R16G16_FLOAT, o.eye_width, o.eye_height, flat_pitch);
        CopyIn(eye.depth.Get(), flat.Get(), 0, DXGI_FORMAT_R32_FLOAT, o.eye_width, o.eye_height, flat_pitch);
        const D3D12_RESOURCE_BARRIER ready[] = {Transition(eye.motion.Get(), D3D12_RESOURCE_STATE_COPY_DEST, kReadable),
                                                Transition(eye.depth.Get(), D3D12_RESOURCE_STATE_COPY_DEST, kReadable)};
        g_list->ResourceBarrier(2, ready);
        if (use_sr) eye.upscaled = Texture(o.sr_width, o.sr_height, kRgba, kReadable, uav);
        if (use_nr) {
            const bool after_sr = use_sr && std::find(o.chain.begin(), o.chain.end(), "sr") < std::find(o.chain.begin(), o.chain.end(), "nr");
            eye.neural = Texture(after_sr ? o.sr_width : o.eye_width, after_sr ? o.sr_height : o.eye_height, kRgba, kReadable, uav);
        }
        if (use_chain_scale) eye.chained = Texture(o.scale_width, o.scale_height, kRgba, kReadable, uav);
        if (resize) eye.scaled = Texture(o.target_width, o.target_height, kRgba, kReadable, uav);
        if (use_reshade) eye.reshade.Load(o.reshade_preset, o.reshade_shaders, o.reshade_textures, o.reshade_mix, reshade_width, reshade_height);
    }
    Submit();
    OpticalFlow flow;
    const bool use_flow = o.flow_height > 0 && flow.Create(eyes, o.eye_width, o.eye_height, o.flow_height, static_cast<NV_OF_PERF_LEVEL>(o.flow_level));
    if (o.flow_height > 0 && !use_flow) Fail("Optical flow is unavailable; use --flow-height 0 to run without motion");
    UINT64 flow_ready = 0;
    const bool sr_before_nr = use_sr && use_nr && std::find(o.chain.begin(), o.chain.end(), "sr") < std::find(o.chain.begin(), o.chain.end(), "nr");
    for (Eye& eye : pool) {
        if (use_sr) {
            SetDlss(eye, o, eye.color.Get(), o.eye_width, o.eye_height, true);
            result = core_create(g_list.Get(), FEATURE_DLSS, g_params, &eye.sr);
            if (result != NGX_SUCCESS) Fail("DLSS create failed: 0x%08X", static_cast<unsigned>(result));
            Submit();
        }
        if (use_nr) {
            if (sr_before_nr) SetNeural(eye, o, eye.upscaled.Get(), o.sr_width, o.sr_height, NR_POSTPASS_QUALITY, true);
            else SetNeural(eye, o, eye.color.Get(), o.eye_width, o.eye_height, NR_QUALITY, true);
            result = shim_create(nr_create, g_list.Get(), FEATURE_NR, g_params, &eye.nr);
            if (result != NGX_SUCCESS) Fail("NR create failed: 0x%08X", static_cast<unsigned>(result));
            Submit();
        }
    }
    std::fprintf(stderr, "ready\n"); std::fflush(stderr);

    const size_t input_bytes = size_t(o.width) * o.height * 3 / 2, output_bytes = size_t(packed_width) * packed_height * 3 / 2;
    FrameQueue input(3);
    SlotQueue finished(kSlots), available(kSlots);
    for (int i = 0; i < kSlots; ++i) available.Push(i);
    HANDLE in_file = GetStdHandle(STD_INPUT_HANDLE), out_file = GetStdHandle(STD_OUTPUT_HANDLE);
    std::thread reader([&] {
        for (;;) {
            std::vector<uint8_t> frame(input_bytes);
            if (!ReadAll(in_file, frame.data(), input_bytes)) break;
            input.Push(std::move(frame));
        }
        input.Close();
    });
    std::thread writer([&] {
        std::vector<uint8_t> tight(output_bytes);
        int index = 0;
        while (finished.Pop(index)) {
            Slot& slot = slots[index];
            if (slot.fence) {
                WaitFor(slot.fence);
                uint8_t* mapped = nullptr;
                Check(slot.readback->Map(0, nullptr, reinterpret_cast<void**>(&mapped)), "Readback map");
                for (UINT y = 0; y < packed_height; ++y) std::memcpy(tight.data() + size_t(packed_width) * y, mapped + UINT64(out_luma_pitch) * y, packed_width);
                for (UINT y = 0; y < packed_height / 2; ++y)
                    std::memcpy(tight.data() + size_t(packed_width) * packed_height + size_t(packed_width) * y, mapped + out_chroma_offset + UINT64(out_chroma_pitch) * y, packed_width);
                D3D12_RANGE none{0, 0};
                slot.readback->Unmap(0, &none);
                if (!WriteAll(out_file, tight.data(), output_bytes)) Fail("Output pipe closed");
            }
            available.Push(index);
        }
    });

    const auto started = std::chrono::steady_clock::now();
    double gpu_total = 0.;
    long long index = 0;
    std::vector<uint8_t> frame;
    Check(g_list->Close(), "Close");
    while (input.Pop(frame)) {
        const auto frame_started = std::chrono::steady_clock::now();
        const bool reset = index == 0;
        int slot_index = 0;
        available.Pop(slot_index);
        Slot& slot = slots[slot_index];
        WaitFor(slot.fence);
        // ReShade uniforms live in one shared buffer, so its frames must not overlap.
        if (use_reshade) WaitFor(g_fence_value);
        Check(slot.allocator->Reset(), "Allocator reset");
        Check(g_list->Reset(slot.allocator.Get(), nullptr), "List reset");
        auto upload = slot.upload;
        for (UINT y = 0; y < o.height; ++y) std::memcpy(slot.upload_memory + UINT64(luma_pitch) * y, frame.data() + size_t(o.width) * y, o.width);
        for (UINT y = 0; y < o.height / 2; ++y)
            std::memcpy(slot.upload_memory + chroma_offset + UINT64(chroma_pitch) * y, frame.data() + size_t(o.width) * o.height + size_t(o.width) * y, o.width);
        {
            const D3D12_RESOURCE_BARRIER to_copy[] = {Transition(source_luma.Get(), kReadable, D3D12_RESOURCE_STATE_COPY_DEST),
                                                      Transition(source_chroma.Get(), kReadable, D3D12_RESOURCE_STATE_COPY_DEST)};
            g_list->ResourceBarrier(2, to_copy);
            CopyIn(source_luma.Get(), upload.Get(), 0, DXGI_FORMAT_R8_UNORM, o.width, o.height, luma_pitch);
            CopyIn(source_chroma.Get(), upload.Get(), chroma_offset, DXGI_FORMAT_R8G8_UNORM, o.width / 2, o.height / 2, chroma_pitch);
            const D3D12_RESOURCE_BARRIER to_read[] = {Transition(source_luma.Get(), D3D12_RESOURCE_STATE_COPY_DEST, kReadable),
                                                      Transition(source_chroma.Get(), D3D12_RESOURCE_STATE_COPY_DEST, kReadable)};
            g_list->ResourceBarrier(2, to_read);
        }
        for (int position = 0; position < eyes; ++position) {
            // The swap happens at the input so each engine keeps following one stable eye.
            const int source_eye = o.swap ? eyes - 1 - position : position;
            Eye& eye = pool[position];
            const int sy = source_eye / o.columns, sx = source_eye % o.columns;
            auto to_write = Transition(eye.color.Get(), kReadable, kWrite);
            g_list->ResourceBarrier(1, &to_write);
            Constants c{{int(sx * o.eye_width), int(sy * o.eye_height)}, {0, 0}, {int(o.eye_width), int(o.eye_height)}, {0.f, 0.f}};
            passes.Dispatch("DecodeNV12", c, o.eye_width, o.eye_height, source_luma.Get(), DXGI_FORMAT_R8_UNORM, source_chroma.Get(), DXGI_FORMAT_R8G8_UNORM, eye.color.Get(), kRgba, nullptr, kRgba);
            const D3D12_RESOURCE_BARRIER done[] = {WriteBarrier(eye.color.Get()), Transition(eye.color.Get(), kWrite, kReadable)};
            g_list->ResourceBarrier(2, done);
            if (use_flow) {
                ID3D12Resource* gray = flow.At(position).gray[flow.Current()].Get();
                auto to_gray = Transition(gray, D3D12_RESOURCE_STATE_COMMON, kWrite);
                g_list->ResourceBarrier(1, &to_gray);
                Constants g{{0, 0}, {int(flow.Width()), int(flow.Height())}, {int(o.eye_width), int(o.eye_height)},
                            {float(o.eye_width) / flow.Width(), float(o.eye_height) / flow.Height()}};
                passes.Dispatch("FlowGray", g, flow.Width(), flow.Height(), eye.color.Get(), kRgba, nullptr, kRgba, gray, DXGI_FORMAT_R8_UNORM, nullptr, DXGI_FORMAT_R8_UNORM);
                const D3D12_RESOURCE_BARRIER gray_done[] = {WriteBarrier(gray), Transition(gray, kWrite, D3D12_RESOURCE_STATE_COMMON)};
                g_list->ResourceBarrier(2, gray_done);
            }
        }
        if (use_flow) {
            // NVOFA runs between these two submissions; only the first frame has no reference.
            Check(g_list->Close(), "Close");
            ID3D12CommandList* lists[] = {g_list.Get()};
            g_queue->ExecuteCommandLists(1, lists);
            Check(g_list->Reset(slot.allocator.Get(), nullptr), "List reset");
            if (index > 0) flow.Execute(++flow_ready, false);
        }
        for (int position = 0; position < eyes; ++position) {
            Eye& eye = pool[position];
            if (use_flow) {
                ID3D12Resource* vectors = flow.At(position).flow.Get();
                const D3D12_RESOURCE_BARRIER begin[] = {Transition(eye.motion.Get(), kReadable, kWrite), Transition(vectors, D3D12_RESOURCE_STATE_COMMON, kReadable)};
                g_list->ResourceBarrier(2, begin);
                const UINT grid = flow.Grid();
                Constants m{{int(grid), index > 0 ? 1 : 0}, {int(o.eye_width), int(o.eye_height)}, {int((flow.Width() + grid - 1) / grid), int((flow.Height() + grid - 1) / grid)},
                            {float(o.eye_width) / flow.Width(), float(o.eye_height) / flow.Height()}};
                passes.Dispatch("FlowToMotion", m, o.eye_width, o.eye_height, eye.color.Get(), kRgba, vectors, DXGI_FORMAT_R16G16_SINT, eye.motion.Get(), DXGI_FORMAT_R16G16_FLOAT, nullptr, DXGI_FORMAT_R16G16_FLOAT);
                const D3D12_RESOURCE_BARRIER finish[] = {WriteBarrier(eye.motion.Get()), Transition(eye.motion.Get(), kWrite, kReadable), Transition(vectors, kReadable, D3D12_RESOURCE_STATE_COMMON)};
                g_list->ResourceBarrier(3, finish);
            }
            ID3D12Resource* current = eye.color.Get();
            UINT current_width = o.eye_width, current_height = o.eye_height;
            for (const std::string& stage : o.chain) {
                if (stage == "nr") {
                    auto to_write = Transition(eye.neural.Get(), kReadable, kWrite);
                    g_list->ResourceBarrier(1, &to_write);
                    SetNeural(eye, o, current, current_width, current_height, sr_before_nr ? NR_POSTPASS_QUALITY : NR_QUALITY, reset);
                    result = shim_evaluate(nr_evaluate, g_list.Get(), eye.nr, g_params, nullptr);
                    if (result != NGX_SUCCESS) Fail("NR evaluate failed: 0x%08X", static_cast<unsigned>(result));
                    const D3D12_RESOURCE_BARRIER done[] = {WriteBarrier(eye.neural.Get()), Transition(eye.neural.Get(), kWrite, kReadable)};
                    g_list->ResourceBarrier(2, done);
                    current = eye.neural.Get();
                } else if (stage == "sr") {
                    auto to_write = Transition(eye.upscaled.Get(), kReadable, kWrite);
                    g_list->ResourceBarrier(1, &to_write);
                    SetDlss(eye, o, current, current_width, current_height, reset);
                    result = core_evaluate(g_list.Get(), eye.sr, g_params, nullptr);
                    if (result != NGX_SUCCESS) Fail("DLSS evaluate failed: 0x%08X", static_cast<unsigned>(result));
                    const D3D12_RESOURCE_BARRIER done[] = {WriteBarrier(eye.upscaled.Get()), Transition(eye.upscaled.Get(), kWrite, kReadable)};
                    g_list->ResourceBarrier(2, done);
                    current = eye.upscaled.Get(); current_width = o.sr_width; current_height = o.sr_height;
                } else if (stage == "scale") {
                    auto to_write = Transition(eye.chained.Get(), kReadable, kWrite);
                    g_list->ResourceBarrier(1, &to_write);
                    Constants c{{0, 0}, {int(o.scale_width), int(o.scale_height)}, {int(current_width), int(current_height)},
                                {float(current_width) / o.scale_width, float(current_height) / o.scale_height}};
                    passes.Dispatch(o.resize_pass, c, o.scale_width, o.scale_height, current, kRgba, nullptr, kRgba, eye.chained.Get(), kRgba, nullptr, kRgba);
                    const D3D12_RESOURCE_BARRIER done[] = {WriteBarrier(eye.chained.Get()), Transition(eye.chained.Get(), kWrite, kReadable)};
                    g_list->ResourceBarrier(2, done);
                    current = eye.chained.Get(); current_width = o.scale_width; current_height = o.scale_height;
                } else if (stage == "reshade") {
                    eye.reshade.Run(current, passes, double(index) / 60., uint32_t(index));
                    current = eye.reshade.Output();
                }
            }
            if (resize) {
                auto to_write = Transition(eye.scaled.Get(), kReadable, kWrite);
                g_list->ResourceBarrier(1, &to_write);
                Constants c{{0, 0}, {int(o.target_width), int(o.target_height)}, {int(current_width), int(current_height)},
                            {float(current_width) / o.target_width, float(current_height) / o.target_height}};
                passes.Dispatch(o.resize_pass, c, o.target_width, o.target_height, current, kRgba, nullptr, kRgba, eye.scaled.Get(), kRgba, nullptr, kRgba);
                const D3D12_RESOURCE_BARRIER done[] = {WriteBarrier(eye.scaled.Get()), Transition(eye.scaled.Get(), kWrite, kReadable)};
                g_list->ResourceBarrier(2, done);
                current = eye.scaled.Get();
            }
            const int dy = position / o.columns, dx = position % o.columns;
            Constants pack{{0, 0}, {int(dx * o.target_width), int(dy * o.target_height)}, {int(o.target_width), int(o.target_height)}, {0.f, 0.f}};
            passes.Dispatch("PackNV12", pack, o.target_width, o.target_height, current, kRgba, nullptr, kRgba, out_luma.Get(), DXGI_FORMAT_R8_UNORM, out_chroma.Get(), DXGI_FORMAT_R8G8_UNORM);
            const D3D12_RESOURCE_BARRIER packed[] = {WriteBarrier(out_luma.Get()), WriteBarrier(out_chroma.Get())};
            g_list->ResourceBarrier(2, packed);
        }
        flow.Swap();
        const bool emit = index >= o.skip;
        if (emit) {
            const D3D12_RESOURCE_BARRIER to_copy[] = {Transition(out_luma.Get(), kWrite, D3D12_RESOURCE_STATE_COPY_SOURCE), Transition(out_chroma.Get(), kWrite, D3D12_RESOURCE_STATE_COPY_SOURCE)};
            g_list->ResourceBarrier(2, to_copy);
            CopyOut(slot.readback.Get(), 0, out_luma.Get(), DXGI_FORMAT_R8_UNORM, packed_width, packed_height, out_luma_pitch);
            CopyOut(slot.readback.Get(), out_chroma_offset, out_chroma.Get(), DXGI_FORMAT_R8G8_UNORM, packed_width / 2, packed_height / 2, out_chroma_pitch);
            const D3D12_RESOURCE_BARRIER to_write[] = {Transition(out_luma.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, kWrite), Transition(out_chroma.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, kWrite)};
            g_list->ResourceBarrier(2, to_write);
        }
        Check(g_list->Close(), "Close");
        ID3D12CommandList* lists[] = {g_list.Get()};
        g_queue->ExecuteCommandLists(1, lists);
        Check(g_queue->Signal(g_fence.Get(), ++g_fence_value), "Signal");
        slot.fence = emit ? g_fence_value : 0;
        if (!emit) WaitFor(g_fence_value);
        finished.Push(slot_index);
        gpu_total += std::chrono::duration<double>(std::chrono::steady_clock::now() - frame_started).count();
        ++index;
        if (index % 10 == 0) { std::fprintf(stderr, "frame %lld\n", index); std::fflush(stderr); }
    }
    finished.Close();
    writer.join();
    reader.join();
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    std::fprintf(stderr, "done %lld frames %.2f s, %.2f fps, %.1f ms/frame in processing thread\n", index, seconds, index / seconds, 1000. * gpu_total / std::max(1ll, index));
    return 0;
}
