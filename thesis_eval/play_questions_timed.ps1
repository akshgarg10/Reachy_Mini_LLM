# Plays a question bank through your laptop speakers on a fixed timer, for a live
# over-the-air eval of the robot: laptop speaker -> Reachy's own mic -> VAD -> STT ->
# LLM -> TTS -> Reachy's speaker. Unlike play_questions.ps1 (manual, press-Enter
# between questions), this runs unattended so a 5-repeat run doesn't need babysitting.
#
# It writes playback_log.csv (which question was played when) purely as a cross-check.
# The authoritative record is the Jetson's turn log - scoring joins turns to questions
# by transcript similarity, not by clock, so the two machines' clocks need not agree.
#
# Run this ON YOUR LAPTOP, not the Jetson - it needs real speakers near the robot.
#
# Setup (one-time): copy from the Jetson into the same folder as this script:
#   thesis_eval/audio/*.wav            (as a nested "audio" subfolder, or flat)
#   thesis_eval/questions_brisbane_tourism.csv
#
# Usage:
#   powershell -ExecutionPolicy Bypass -File play_questions_timed.ps1
#   powershell -ExecutionPolicy Bypass -File play_questions_timed.ps1 -Repeats 1 -IntervalSeconds 45

param(
    [string]$QuestionsCsv = "questions_brisbane_tourism.csv",
    [int]$IntervalSeconds = 60,
    [int]$Repeats = 5,
    # Longer pause between repeats: the app keeps one rolling dialog history for the
    # whole session, so this is just breathing room to check the Jetson's log mid-run.
    [int]$BetweenRepeatsSeconds = 90,
    [string]$PlaybackLog = "playback_log.csv"
)

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$CsvPath = Join-Path $ScriptDir $QuestionsCsv
$NestedAudioDir = Join-Path $ScriptDir "audio"
$AudioDir = if (Test-Path $NestedAudioDir) { $NestedAudioDir } else { $ScriptDir }
$LogPath = Join-Path $ScriptDir $PlaybackLog

if (-not (Test-Path $CsvPath)) {
    Write-Host "Missing $QuestionsCsv next to this script - copy it from the Jetson's thesis_eval/ folder." -ForegroundColor Red
    exit 1
}

$questions = Import-Csv $CsvPath
$missing = $questions | Where-Object { -not (Test-Path (Join-Path $AudioDir "$($_.id).wav")) }
if ($missing) {
    Write-Host "Missing WAVs for: $($missing.id -join ', ')" -ForegroundColor Red
    Write-Host "Generate them on the Jetson with generate_question_audio.py --questions $QuestionsCsv" -ForegroundColor Red
    exit 1
}

$total = $questions.Count * $Repeats
$estMin = [math]::Round((($questions.Count * $IntervalSeconds * $Repeats) + ($BetweenRepeatsSeconds * ($Repeats - 1))) / 60.0, 1)

Write-Host ""
Write-Host "Question bank : $QuestionsCsv ($($questions.Count) questions)" -ForegroundColor Cyan
Write-Host "Plan          : $Repeats repeat(s) = $total trials, ${IntervalSeconds}s apart" -ForegroundColor Cyan
Write-Host "Estimated time: ~$estMin minutes" -ForegroundColor Cyan
Write-Host "Playback log  : $LogPath" -ForegroundColor Cyan
Write-Host ""
Write-Host "Before starting, on the Jetson:" -ForegroundColor Yellow
Write-Host "  - llama-server and whisper-server are up" -ForegroundColor Yellow
Write-Host "  - the app is running with --local-speech and REACHY_MINI_TURN_LOG set" -ForegroundColor Yellow
Write-Host "  - you saw 'Local speech mode started' and 'Audio recording started'" -ForegroundColor Yellow
Write-Host "Put this laptop's speaker near Reachy, at a normal speaking volume." -ForegroundColor Yellow
Write-Host ""
Read-Host "Press Enter to begin"

"repeat,question_id,played_at_utc" | Out-File -FilePath $LogPath -Encoding utf8

$trial = 0
for ($r = 1; $r -le $Repeats; $r++) {
    Write-Host "`n===== REPEAT $r of $Repeats =====" -ForegroundColor Green

    foreach ($q in $questions) {
        $trial++
        $wavPath = Join-Path $AudioDir "$($q.id).wav"
        $stamp = (Get-Date).ToUniversalTime().ToString("o")

        Write-Host "`n[$trial/$total] [$($q.id)] $($q.question)" -ForegroundColor Cyan

        $player = New-Object Media.SoundPlayer $wavPath
        $player.PlaySync()
        "$r,$($q.id),$stamp" | Out-File -FilePath $LogPath -Append -Encoding utf8

        # Interval is measured from the START of playback, so every question gets the
        # same wall-clock budget regardless of how long its own audio ran.
        $elapsed = ((Get-Date).ToUniversalTime() - [datetime]::Parse($stamp).ToUniversalTime()).TotalSeconds
        $remaining = [math]::Max(0, $IntervalSeconds - $elapsed)
        if ($trial -lt $total -and $remaining -gt 0) {
            for ($s = [int]$remaining; $s -gt 0; $s--) {
                Write-Host -NoNewline "`r  next in ${s}s ... (Ctrl+C to abort)   "
                Start-Sleep -Seconds 1
            }
            Write-Host "`r                                        "
        }
    }

    if ($r -lt $Repeats -and $BetweenRepeatsSeconds -gt 0) {
        Write-Host "`nRepeat $r done. Pausing ${BetweenRepeatsSeconds}s before the next one." -ForegroundColor DarkGray
        Start-Sleep -Seconds $BetweenRepeatsSeconds
    }
}

Write-Host "`nAll $total trials played. Now score the run on the Jetson:" -ForegroundColor Green
Write-Host "  python thesis_eval/score_live_run.py --turn-log <path> --condition live_local_3b" -ForegroundColor Green
