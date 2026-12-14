# Use the local standalone viewer worktree when the main Exo checkout lacks it.
$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot
$viewer = Join-Path (Split-Path $root) "NML_Hand_Exo/viewer"
$fallback = Join-Path $HOME ".codex/worktrees/standalone-3d-viewer/NML_Hand_Exo/viewer"
$previous = $env:EMG2POSE_EXO_VIEWER
try {
    if (-not $previous -and -not (Test-Path "$viewer/demo/export_myohand.py") -and
        (Test-Path "$fallback/demo/export_myohand.py")) {
        $env:EMG2POSE_EXO_VIEWER = $fallback
    }
    & "$root/.venv/Scripts/python.exe" "$PSScriptRoot/pose_studio.py" --stream @args
} finally {
    $env:EMG2POSE_EXO_VIEWER = $previous
}
