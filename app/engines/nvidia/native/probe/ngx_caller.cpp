// SPDX-License-Identifier: MIT
// Based on caller_shim.cpp from kos94ok/ComfyUI-DLSS5-NR-Linux. See native/THIRD_PARTY.md.
//
// nvngx_dlssnr.dll checks the module that owns its return address, so every call
// must really return through this DLL. Nothing here may be tail-call optimised.
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <d3d12.h>

using NGXResult = int;
struct NGXHandle;
struct NGXParameter;

// The snippet's Init_Ext takes its last two arguments in the opposite order to NGX core.
using SnippetInitFn = NGXResult(__cdecl*)(unsigned long long, const wchar_t*, ID3D12Device*, const void*, int);
using CreateFn = NGXResult(__cdecl*)(ID3D12GraphicsCommandList*, int, NGXParameter*, NGXHandle**);
using EvaluateFn = NGXResult(__cdecl*)(ID3D12GraphicsCommandList*, const NGXHandle*, const NGXParameter*, void*);
using ReleaseFn = NGXResult(__cdecl*)(NGXHandle*);

static volatile LONG g_sink = 0;
static __forceinline NGXResult Finish(NGXResult result) {
    g_sink = static_cast<LONG>(result);
    return result;
}

extern "C" {
__declspec(dllexport) __declspec(noinline) NGXResult __cdecl CyVR_CallInit(void* real, unsigned long long app,
    const wchar_t* path, ID3D12Device* device, int version, const void* info) {
    return Finish(reinterpret_cast<SnippetInitFn>(real)(app, path, device, info, version));
}
__declspec(dllexport) __declspec(noinline) NGXResult __cdecl CyVR_CallCreate(void* real, ID3D12GraphicsCommandList* list,
    int feature, NGXParameter* params, NGXHandle** handle) {
    return Finish(reinterpret_cast<CreateFn>(real)(list, feature, params, handle));
}
__declspec(dllexport) __declspec(noinline) NGXResult __cdecl CyVR_CallEvaluate(void* real, ID3D12GraphicsCommandList* list,
    const NGXHandle* handle, const NGXParameter* params, void* callback) {
    return Finish(reinterpret_cast<EvaluateFn>(real)(list, handle, params, callback));
}
__declspec(dllexport) __declspec(noinline) NGXResult __cdecl CyVR_CallRelease(void* real, NGXHandle* handle) {
    return Finish(reinterpret_cast<ReleaseFn>(real)(handle));
}
}
