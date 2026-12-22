Continuum Viewer @VERSION@ for Windows (x64)

This build has not been tested on a real Windows GPU yet: you may be the
first to run it. Whether it works or not, please tell us how it went:
https://github.com/bupfff/continuum/issues/new?template=tried-it.yml

1. Unzip the whole folder and open "Continuum Viewer.exe". It is not
   signed: if Windows shows "Windows protected your PC", choose More info,
   then Run anyway.
2. The first start builds the GPU programs, which can take a minute or more.
   The black window beside the viewer shows its messages; keep it open.
3. If it does not start, or looks wrong, open a terminal in this folder and
   try the other graphics backend:

     set WGPU_BACKEND=dx12
     "Continuum Viewer.exe"

   (or WGPU_BACKEND=vulkan). In PowerShell: $env:WGPU_BACKEND="dx12"
4. For a report, paste what this prints:

     "Continuum Viewer.exe" --gpus

It needs a GPU with compute shaders and a current driver; glass and
streamed scenes need hardware ray tracing (NVIDIA RTX, AMD RX 6000 or
later, Intel Arc).

W A S D move, drag to look, Shift to go faster, H hides the panel, Esc
quits. Drop a .glb or .gltf file on the window to open it.

License: LICENSE.md (PolyForm Noncommercial 1.0.0). dxcompiler.dll and
dxil.dll are Microsoft's DirectX Shader Compiler, under its own licenses
(DXC-LICENSE files).
