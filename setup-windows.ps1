$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
Set-Location $PSScriptRoot
New-Item -ItemType Directory -Path 'runtime','models' -Force | Out-Null
$engineUrl = 'https://github.com/ggml-org/llama.cpp/releases/download/b13837/llama-b13837-bin-win-cpu-x64.zip'
$modelUrl = 'https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/resolve/09816acd5d99df7be770d85ea30822623dab342c/SmolLM2-135M-Instruct-Q4_K_M.gguf'
$zip = 'runtime/llama.zip'
$model = 'models/SmolLM2-135M-Instruct-Q4_K_M.gguf'
function Fetch-Verified($url, $path, $expectedHash) {
    if (-not (Test-Path -LiteralPath $path)) {
        Invoke-WebRequest -Uri $url -OutFile $path -TimeoutSec 600
    }
    if ((Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash -ne $expectedHash) {
        throw "Unexpected checksum: $path. Inspect the file before replacing it."
    }
}
Fetch-Verified $engineUrl $zip '34849D991854BD5C1FE021415E14E872FF58152ADC56B51AC91D1E5D3FBE7883'
Fetch-Verified $modelUrl $model '2E8040CEAE7815ABE0DCB3540B9995EAA1FA0D2CA9E797D0A635AE4433C68C2D'
if (-not (Test-Path 'runtime/llama/llama-server.exe')) {
    Expand-Archive -LiteralPath $zip -DestinationPath 'runtime/llama'
}
python -m pip install --target runtime/python psutil==7.1.3
if ($LASTEXITCODE -ne 0) { throw 'Telemetry installation failed' }
python -m unittest -v
if ($LASTEXITCODE -ne 0) { throw 'Tests failed' }
