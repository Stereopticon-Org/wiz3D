# Vulkan smoke-test sweep driver.
#
# Walks every output mode plus the AutoFocus / LaserSight / OSD toggles,
# rewriting wiz3D_Config.xml + UserProfile.xml between runs, and greps
# the layer log for the init lines that prove each feature reached its
# intended code path. Prints a table at the end.

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)   # tools/vk_smoketest -> tools -> repo root
$deploy = Join-Path $root 'releases\wiz3D\Stereo-Injector\Vulkan\64-bit'
$exe = Join-Path $PSScriptRoot 'bin\Release\x64\vk_smoketest.exe'
$config = Join-Path $deploy 'wiz3D_Config.xml'
$userProfile = Join-Path $PSScriptRoot 'bin\Release\x64\UserProfile.xml'
$logPath = Join-Path $deploy 'wiz3D_Logs\S3DWrapperVK.log'

if (-not (Test-Path $exe)) { throw "Smoke test exe not found: $exe" }
if (-not (Test-Path $config)) { throw "Config not found: $config" }

# Preserve the original config; restore in a finally block.
$configBackup = "$config.sweep.bak"
Copy-Item $config $configBackup -Force

$env:VK_LAYER_PATH = $deploy
$env:VK_ADD_LAYER_PATH = $deploy
$env:VK_INSTANCE_LAYERS = 'VK_LAYER_wiz3D_stereo'
$env:VK_LOADER_LAYERS_ENABLE = 'VK_LAYER_wiz3D_stereo'

$modes = @(
    @{ Id = 1;  Name = 'HalfSBS' }
    @{ Id = 2;  Name = 'FullSBS' }
    @{ Id = 3;  Name = 'HalfTAB' }
    @{ Id = 4;  Name = 'FullTAB' }
    @{ Id = 5;  Name = 'Anaglyph' }
    @{ Id = 6;  Name = 'RowIL' }
    @{ Id = 7;  Name = 'ColumnIL' }
    @{ Id = 8;  Name = 'Checker' }
    @{ Id = 9;  Name = 'SRWeave' }
    @{ Id = 10; Name = 'Mirror' }
    @{ Id = 11; Name = '3DVisionGlasses' }
    @{ Id = 12; Name = 'Katanga' }
    @{ Id = 13; Name = 'Zondision' }
)

# Write a UserProfile with every testable feature on. Schema mirrors the
# one S3DAPI/ReadData.cpp parses: Input elements (LaserSightEnable,
# StereoActive, SwapEyes...) are DIRECT children of <Profile>, not nested
# inside an <Input> wrapper. Separation is one value per game, a direct
# child of <Profile> next to <AutoConvergenceBudget>; a preset holds only
# its Convergence and DepthAssist. <Presets> container holds per-index
# <Preset> entries (Active attribute picks the preset the user was on). See
# C:\Users\<user>\AppData\Roaming\wiz3D\UserProfile.xml on a real install
# for canonical layout.
$up = @'
<?xml version="1.0" encoding="utf-8"?>
<Profiles Version="1">
  <Profile Name="vk_smoketest">
    <File Name="vk_smoketest.exe"/>
    <StereoActive Value="1"/>
    <LaserSightEnable Value="1"/>
    <Separation Value="0.050000"/>
    <Presets Active="0">
      <Preset Index="0"><Convergence Value="10.000000"/><DepthAssist Value="AutoFocus"/></Preset>
      <Preset Index="1"><Convergence Value="10.000000"/><DepthAssist Value="AutoFocus"/></Preset>
      <Preset Index="2"><Convergence Value="10.000000"/><DepthAssist Value="AutoFocus"/></Preset>
    </Presets>
  </Profile>
</Profiles>
'@
Set-Content -Path $userProfile -Value $up -Encoding UTF8

# ShowFPS lives at the Config.xml GlobalSettings level, not UserProfile.
# Flip it to 1 inside the already-backed-up config so the mode sweep
# exercises the OSD compute pipeline too.
(Get-Content $config -Raw) `
    -replace '<ShowFPS Value="[^"]*"/>', '<ShowFPS Value="1"/>' `
    | Set-Content -Path $config -Encoding UTF8

$results = @()

try
{
    foreach ($m in $modes)
    {
        # Rewrite OutputMode in the config file. The field format is
        # <OutputMode Value="SRWeave"/>.
        (Get-Content $config -Raw) `
            -replace '<OutputMode Value="[^"]*"/>', "<OutputMode Value=`"$($m.Name)`"/>" `
            | Set-Content -Path $config -Encoding UTF8

        # Rename the old log aside so we only grep this run's output.
        if (Test-Path $logPath) { Remove-Item $logPath -Force -ErrorAction SilentlyContinue }

        Write-Host "[sweep] OutputMode $($m.Id) ($($m.Name))..." -NoNewline
        $null = & $exe 15 2>&1
        Start-Sleep -Milliseconds 200

        $log = if (Test-Path $logPath) { Get-Content $logPath -Raw } else { '' }

        # Grep key feature init lines.
        $layerLoaded      = ($log -match 'S3DWrapperVK attached')
        $memBudget        = ($log -match 'ext: VK_EXT_memory_budget')
        $weaveReady       = ($log -match 'Weave: shared textures ready')
        $laserSightReady  = ($log -match 'LaserSight: compute pipeline ready')
        $osdReady         = ($log -match 'OSD compute: ready|OSD: status strip')
        $autoFocusReady   = ($log -match 'AutoFocus: ShiftFinderVK ready')
        $threeDVisionTry  = ($log -match '3DVision:')
        $katangaTry       = ($log -match 'Katanga:')
        # Zondision logs via OutputDebugStringA (DbgView-only), not the file.
        # Infer selection from the "mode not wired" line NOT firing for mode 13.
        $zondisionTry     = ($m.Id -eq 13) -and -not ($log -match 'OutputMode 13.*not yet wired')
        $cleanTeardown    = ($log -match 'S3DWrapperVK detached')

        $status = if ($cleanTeardown -and $layerLoaded) { 'OK' } else { 'FAIL' }
        Write-Host " $status"

        $results += [pscustomobject]@{
            Mode     = $m.Name
            Status   = $status
            Weave    = if ($weaveReady)      { '*' } else { '-' }
            Laser    = if ($laserSightReady) { '*' } else { '-' }
            OSD      = if ($osdReady)        { '*' } else { '-' }
            AutoFoc  = if ($autoFocusReady)  { '*' } else { '-' }
            VK3D     = if ($threeDVisionTry) { '*' } else { '-' }
            Katanga  = if ($katangaTry)      { '*' } else { '-' }
            Zond     = if ($zondisionTry)    { '*' } else { '-' }
            MemBudg  = if ($memBudget)       { '*' } else { '-' }
        }
    }
}
finally
{
    Copy-Item $configBackup $config -Force
    Remove-Item $configBackup -Force -ErrorAction SilentlyContinue
    if (Test-Path $userProfile) { Remove-Item $userProfile -Force -ErrorAction SilentlyContinue }
}

Write-Host ""
Write-Host "=== Smoke-test sweep results ==="
$results | Format-Table -AutoSize
