# Plays each thesis_eval question WAV in order through your speakers, pausing after
# each one so you can listen to Reachy's live reply before moving to the next.
#
# Run this ON YOUR LAPTOP (not the Jetson) - it needs your actual speakers, and your
# laptop's mic is what Reachy's browser session is listening through.
#
# Setup (one-time): copy these from the Jetson into the same folder as this script -
# either as a nested "audio" subfolder or flat, both layouts work:
#   thesis_eval/audio/*.wav
#   thesis_eval/questions.csv
#
# Usage:
#   powershell -ExecutionPolicy Bypass -File play_questions.ps1
# (or right-click -> Run with PowerShell)

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$QuestionsCsv = Join-Path $ScriptDir "questions.csv"

# Works with either layout: WAVs in an "audio" subfolder next to this script, or
# everything (script, WAVs, questions.csv) dumped flat in the same folder.
$NestedAudioDir = Join-Path $ScriptDir "audio"
if (Test-Path $NestedAudioDir) {
    $AudioDir = $NestedAudioDir
} else {
    $AudioDir = $ScriptDir
}

if (-not (Test-Path $QuestionsCsv)) {
    Write-Host "Missing questions.csv next to this script - copy it from the Jetson's thesis_eval/ folder." -ForegroundColor Red
    exit 1
}

$questions = Import-Csv $QuestionsCsv

Write-Host "`nBefore starting: open the Gradio tab, click the mic, and make sure it's listening.`n" -ForegroundColor Yellow
Read-Host "Press Enter when you're ready to begin"

foreach ($q in $questions) {
    $wavPath = Join-Path $AudioDir "$($q.id).wav"
    if (-not (Test-Path $wavPath)) {
        Write-Host "Skipping $($q.id): $wavPath not found" -ForegroundColor Red
        continue
    }

    Write-Host "`n----------------------------------------"
    Write-Host "[$($q.id)] $($q.question)" -ForegroundColor Cyan
    Write-Host "Playing..." -ForegroundColor DarkGray

    $player = New-Object Media.SoundPlayer $wavPath
    $player.PlaySync()

    Write-Host "Done playing. Listen for Reachy's reply." -ForegroundColor DarkGray
    Read-Host "Press Enter once Reachy has finished responding to continue to the next question"
}

Write-Host "`nAll questions played." -ForegroundColor Green
