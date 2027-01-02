# Native Windows deployment for DetoxSocMed-MD (PowerShell 5.1+).
# No Docker, WSL, VS Code, cloud account, or external port exposure.
[CmdletBinding()]
param(
    [switch]$Status,
    [string]$ColabUrl = $env:DETOXSOCMED_COLAB_URL
)
$ErrorActionPreference = 'Stop'
$TaskName = 'DetoxSocMed-Dashboard-8502'
$Description = 'DetoxSocMed native Windows localhost dashboard (managed installer)'
$Remote = 'https://github.com/damyd2/DetoxSocMed-MD.git'
$Branch = 'research/experimental-evaluation'
$Root = Join-Path $env:LOCALAPPDATA 'DetoxSocMed-Native'
$Repo = Join-Path $Root 'repo'
$App = Join-Path $Repo 'research_dashboard.py'
$Python = Join-Path $Repo '.dashboard-venv\Scripts\python.exe'
$Log = Join-Path $Root 'dashboard.log'
$HealthUrl = 'http://127.0.0.1:8502/_stcore/health'

function Test-DashboardHealth {
    $response = $null
    $reader = $null
    try {
        $request = [System.Net.HttpWebRequest]::Create($HealthUrl)
        $request.Proxy = $null
        $request.Timeout = 3000
        $request.ReadWriteTimeout = 3000
        $response = $request.GetResponse()
        $reader = [System.IO.StreamReader]::new($response.GetResponseStream())
        return ($response.StatusCode -eq 200 -and $reader.ReadToEnd().Trim() -eq 'ok')
    } catch {
        return $false
    } finally {
        if ($reader) { $reader.Dispose() }
        if ($response) { $response.Dispose() }
    }
}

function Get-DashboardTask {
    Get-ScheduledTask -TaskName $TaskName -TaskPath '\' -ErrorAction SilentlyContinue
}

function Quote-PS([string]$Value) {
    "'" + $Value.Replace("'", "''") + "'"
}

if ($env:OS -ne 'Windows_NT') {
    throw 'Run this installer in Windows PowerShell on your actual PC, not a VS Code Linux terminal.'
}
Import-Module ScheduledTasks

$existing = Get-DashboardTask
if ($existing -and $existing.Description -ne $Description) {
    throw "A different scheduled task named $TaskName already exists. No task was changed."
}
if ($Status) {
    if ($existing) { Write-Host "Task Scheduler: $($existing.State)" }
    else { Write-Host 'Task Scheduler: not registered' }
    if (Test-DashboardHealth) {
        Write-Host 'Server health: ok'
        Write-Host 'URL: http://127.0.0.1:8502/'
        if ($existing -and $existing.State -eq 'Running') { exit 0 }
    } else { Write-Host 'Server health: unavailable' }
    Write-Host "Log: $Log"
    exit 1
}

if ($existing -and $existing.State -eq 'Running' -and (Test-DashboardHealth)) {
    Write-Host 'Dashboard already running under Task Scheduler.'
    Write-Host 'URL: http://127.0.0.1:8502/'
    exit 0
}

# Do not terminate old VS Code forwards or unrelated applications automatically.
$listeners = @([System.Net.NetworkInformation.IPGlobalProperties]::GetIPGlobalProperties().GetActiveTcpListeners() | Where-Object { $_.Port -eq 8502 })
if ($listeners.Count -gt 0) {
    Get-NetTCPConnection -LocalPort 8502 -State Listen -ErrorAction SilentlyContinue |
        Select-Object LocalAddress, LocalPort, OwningProcess | Format-Table
    throw 'Port 8502 is already occupied. Close the old VS Code port forwarding or other confirmed dashboard, then rerun. No process was stopped.'
}

if ((Get-Service -Name Schedule).Status -ne 'Running') {
    throw 'Windows Task Scheduler service is stopped. Ask your Windows administrator to start it.'
}

if ($ColabUrl) {
    $uri = $null
    if (-not [System.Uri]::TryCreate($ColabUrl, [System.UriKind]::Absolute, [ref]$uri) -or
        $uri.Scheme -ne 'https' -or $uri.Host -ne 'colab.research.google.com' -or
        $uri.UserInfo -or -not $uri.IsDefaultPort) {
        throw 'ColabUrl must be an HTTPS Google Colab notebook URL.'
    }
}

$git = Get-Command git.exe -ErrorAction SilentlyContinue
if (-not $git) { throw 'Install free Git for Windows from https://git-scm.com/download/win, reopen PowerShell, then rerun.' }
$launcher = Get-Command py.exe -ErrorAction SilentlyContinue
$nativePython = Get-Command python.exe -ErrorAction SilentlyContinue
if (-not $launcher -and -not $nativePython) {
    throw 'Install free Python for Windows from https://www.python.org/downloads/windows/, reopen PowerShell, then rerun.'
}

New-Item -ItemType Directory -Path $Root -Force | Out-Null
if (-not (Test-Path -LiteralPath $Repo)) {
    & $git.Source clone --depth 1 --single-branch --branch $Branch $Remote $Repo
    if ($LASTEXITCODE -ne 0) { throw 'Git clone failed. Check the Git error above.' }
} else {
    if (-not (Test-Path -LiteralPath (Join-Path $Repo '.git'))) {
        throw "Existing directory is not a Git checkout: $Repo. Rename it before retrying; no files were deleted."
    }
    $origin = (& $git.Source -C $Repo remote get-url origin | Out-String).Trim()
    if ($LASTEXITCODE -ne 0 -or $origin -notin @($Remote, 'https://github.com/damyd2/DetoxSocMed-MD')) {
        throw 'Existing checkout has an unexpected remote; no files were changed.'
    }
    $branchName = (& $git.Source -C $Repo branch --show-current | Out-String).Trim()
    if ($LASTEXITCODE -ne 0 -or $branchName -ne $Branch) {
        throw 'Existing checkout is not on the experimental-evaluation branch; no files were changed.'
    }
    & $git.Source -C $Repo pull --ff-only origin $Branch
    if ($LASTEXITCODE -ne 0) { throw 'Git update stopped safely; resolve local file conflicts before retrying.' }
}
if (-not (Test-Path -LiteralPath $App)) { throw "Missing dashboard source: $App" }

if (-not (Test-Path -LiteralPath $Python)) {
    $venv = Join-Path $Repo '.dashboard-venv'
    if ($launcher) { & $launcher.Source -3 -m venv $venv }
    else { & $nativePython.Source -m venv $venv }
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath $Python)) {
        throw 'Python virtual environment creation failed. Install a supported native Python version and retry.'
    }
}

# Use the dashboard-only dependencies rather than training or GPU packages.
& $Python -m pip install 'streamlit>=1.37,<2' pandas plotly
if ($LASTEXITCODE -ne 0) { throw 'Dashboard dependency installation failed.' }
& $Python -c 'import pandas, streamlit, plotly'
if ($LASTEXITCODE -ne 0) { throw 'Dashboard Python imports failed.' }

# Runner is encoded to avoid profile scripts and path quoting issues.
# No execution-policy change, administrative privileges or stored password.
$lines = @(
    '$ErrorActionPreference = "Continue"'
    ('Set-Location -LiteralPath ' + (Quote-PS $Repo))
    ('$python = ' + (Quote-PS $Python))
    ('$app = ' + (Quote-PS $App))
    ('$log = ' + (Quote-PS $Log))
)
if ($ColabUrl) { $lines += ('$env:DETOXSOCMED_COLAB_URL = ' + (Quote-PS $ColabUrl)) }
$lines += @(
    'while ($true) {'
    '    if ((Test-Path -LiteralPath $log) -and (Get-Item -LiteralPath $log).Length -gt 10485760) {'
    '        Move-Item -LiteralPath $log -Destination ($log + ".previous") -Force'
    '    }'
    '    ("Dashboard start " + (Get-Date -Format o)) | Out-File -FilePath $log -Append'
    '    & $python -m streamlit run $app --server.address 127.0.0.1 --server.port 8502 --server.headless true --browser.gatherUsageStats false *>> $log'
    '    Start-Sleep -Seconds 10'
    '}'
)
$runner = $lines -join [Environment]::NewLine
$encoded = [Convert]::ToBase64String([Text.Encoding]::Unicode.GetBytes($runner))
$account = [System.Security.Principal.WindowsIdentity]::GetCurrent().Name
$psExe = Join-Path $env:SystemRoot 'System32\WindowsPowerShell\v1.0\powershell.exe'
$action = New-ScheduledTaskAction -Execute $psExe -Argument ("-NoLogo -NoProfile -NonInteractive -WindowStyle Hidden -EncodedCommand " + $encoded) -WorkingDirectory $Repo
$trigger = New-ScheduledTaskTrigger -AtLogOn -User $account
$principal = New-ScheduledTaskPrincipal -UserId $account -LogonType Interactive -RunLevel Limited
$settings = New-ScheduledTaskSettingsSet -ExecutionTimeLimit ([TimeSpan]::Zero) -StartWhenAvailable -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -MultipleInstances IgnoreNew -RestartCount 3 -RestartInterval (New-TimeSpan -Minutes 1)

if ($existing -and $existing.State -eq 'Running') { Stop-ScheduledTask -TaskName $TaskName -TaskPath '\' }
Register-ScheduledTask -TaskName $TaskName -TaskPath '\' -Description $Description -Action $action -Trigger $trigger -Principal $principal -Settings $settings -Force | Out-Null
Start-ScheduledTask -TaskName $TaskName -TaskPath '\'

for ($attempt = 0; $attempt -lt 45; $attempt++) {
    $task = Get-DashboardTask
    if ($task -and $task.State -eq 'Running' -and (Test-DashboardHealth)) {
        Write-Host 'Dashboard health: ok'
        Write-Host 'Task Scheduler: Running (automatic startup at Windows sign-in)'
        Write-Host 'URL: http://127.0.0.1:8502/'
        Write-Host "Log: $Log"
        exit 0
    }
    Start-Sleep -Seconds 2
}
throw "Task registration completed, but dashboard health was not verified. Inspect $Log and Task Scheduler."
