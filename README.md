# Project Aria Gen 2 sensor exporter

Export the sensor streams in a Project Aria Gen 2 VRS recording to CSV, and the audio to WAV. The VRS file is not modified.

This is an independent script. It is not an official Meta, Project Aria or Whisper tool.

## Install

```bash
python -m pip install -r requirements.txt
```

## Run

```bash
python export_aria_gen2_sensors.py /path/to/recording.vrs
```

| Option | Purpose |
|---|---|
| `--out DIR` | Output directory (default: `<recording>_csv` next to the VRS) |
| `--transcribe` | Transcribe the microphone with Whisper (needs `pip install faster-whisper`) |
| `--whisper-model NAME` | Whisper model (default: `small`) |
| `--language CODE` | Spoken language (default: `en`; empty string to autodetect) |
| `--audio-sample-rate HZ` | Only if the SDK does not report the rate |

## Output

One CSV each for `eyegaze`, `ppg`, `imu_left`, `imu_right`, `temperature`, `baro0`, `mag0` and `als`, when present in the recording; an `audio/` folder; and `export_report.json`.

## Plots

Draw one PNG for each exported CSV:

```bash
python plot_aria_csv.py /path/to/recording_csv
```

## Limitations

- Video and camera streams stay in the VRS.
- Timestamps are device time, not wall-clock time. Align streams by timestamp, not by row number.
- Check validity columns (such as `combined_gaze_valid`) before analysis.
- Audio chunks are concatenated, so check the chunk timestamp CSV for gaps.
- Transcripts have no speaker labels.

## Privacy

Recordings can contain faces, voices, eye images and location. Get consent, and review data before sharing it.

## License

MIT. See [LICENSE](LICENSE).
