# Gom code + dữ liệu cần thiết thành thư mục kaggle/vn-legal-data/ để upload lên Kaggle (New Dataset).
# Chạy từ thư mục gốc project:  powershell -ExecutionPolicy Bypass -File kaggle\make_dataset.ps1
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$dst  = Join-Path $PSScriptRoot "vn-legal-data"

if (Test-Path $dst) { Remove-Item -Recurse -Force $dst }
New-Item -ItemType Directory -Path $dst, "$dst\output" | Out-Null

# code
foreach ($f in "embed_luat.py","search_luat.py","truy_van.py","bench.py","eval_full.py","cham_lai.py","memory.py","requirements.txt") {
    Copy-Item (Join-Path $root $f) $dst
}
# bộ câu hỏi + cache LLM của các câu đã chấm (đỡ tốn quota API)
Copy-Item (Join-Path $root "eval_questions.csv") $dst
if (Test-Path (Join-Path $root "eval_cache.jsonl")) { Copy-Item (Join-Path $root "eval_cache.jsonl") $dst }
# dữ liệu luật đã bóc tách
Copy-Item (Join-Path $root "output\*.jsonl") "$dst\output"

# KHÔNG copy .env (chứa API key): key đưa vào Kaggle Secrets
Get-ChildItem $dst -Recurse -File | ForEach-Object { "{0,9:N0} B  {1}" -f $_.Length, $_.FullName.Substring($dst.Length + 1) }
Write-Host "`nXong. Upload thư mục: $dst"
