#!/usr/bin/env python3
"""Export numeric / structured Aria Gen2 sensor streams to CSV without changing the VRS.

Usage:
  python export_aria_gen2_sensors.py /path/to/recording.vrs
  python export_aria_gen2_sensors.py /path/to/recording.vrs --out /path/to/output

Every CSV uses original device timestamps, plus seconds relative to the first
sensor timestamp in the file. Video and audio remain in the source VRS.
"""
import argparse
import csv
import json
import math
import wave
from datetime import timedelta
from pathlib import Path

from projectaria_tools.core import data_provider
from projectaria_tools.core.sensor_data import TimeDomain

SENSORS = {
    'eyegaze': 'get_eye_gaze_data_by_index',
    'ppg': 'get_ppg_data_by_index',
    'imu-left': 'get_imu_data_by_index',
    'imu-right': 'get_imu_data_by_index',
    'temperature': 'get_temperature_data_by_index',
    'baro0': 'get_barometer_data_by_index',
    'mag0': 'get_magnetometer_data_by_index',
    'als': 'get_als_data_by_index',
}

# Convert exposed pybind attributes and Eigen / vector payloads to JSON-compatible
# values, without guessing semantics or discarding fields.
def convert(value, depth=0):
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, timedelta):
        # Keep the duration as one integer instead of unpacking its attributes.
        return {'us': value // timedelta(microseconds=1)}
    if depth >= 4:
        return str(value)
    if hasattr(value, 'tolist'):
        try:
            return convert(value.tolist(), depth + 1)
        except Exception:
            pass
    if isinstance(value, (list, tuple)):
        return [convert(v, depth + 1) for v in value]
    if isinstance(value, dict):
        return {str(k): convert(v, depth + 1) for k, v in value.items()}
    # Eigen vectors and similar objects commonly expose x,y,z,w as methods.
    coords = {}
    for key in ('x', 'y', 'z', 'w'):
        member = getattr(value, key, None)
        if callable(member):
            try:
                coords[key] = convert(member(), depth + 1)
            except TypeError:
                pass
    if coords:
        return coords
    # pybind11 classes usually expose public data fields as properties.
    result = {}
    for name in dir(value):
        if name.startswith('_') or name in ('name',):
            continue
        try:
            member = getattr(value, name)
        except Exception:
            continue
        if callable(member):
            continue
        if member is value:
            continue
        try:
            result[name] = convert(member, depth + 1)
        except Exception:
            continue
    return result if result else str(value)


def flatten(prefix, value, out):
    if isinstance(value, dict):
        if not value:
            out[prefix] = '{}'
        for key, sub in value.items():
            flatten(f'{prefix}_{key}' if prefix else str(key), sub, out)
    elif isinstance(value, list):
        # Store variable-sized arrays verbatim as JSON, avoiding guessed units.
        out[prefix] = json.dumps(value, ensure_ascii=False)
    else:
        out[prefix] = value



def _audio_config_value(config, names):
    for name in names:
        try:
            v = getattr(config, name, None)
            if callable(v):
                v = v()
            if v is not None and not isinstance(v, (str, bytes)):
                v = int(v)
                if v > 0:
                    return v
        except (TypeError, ValueError, AttributeError):
            pass
    return None


def _pcm16_shift(provider, sid, total_chunks):
    """Choose one integer down-shift for the whole stream, so loudness is consistent."""
    import numpy as np
    for i in range(total_chunks):
        a = np.asarray(provider.get_audio_data_by_index(sid, i)[0].data)
        if np.issubdtype(a.dtype, np.integer) and a.size and (a.max() > 32767 or a.min() < -32768):
            return 16
    return 0


def _pcm16(data, shift):
    """Convert audio samples to signed PCM16 without per-block normalization."""
    import numpy as np
    a = np.asarray(data)
    if np.issubdtype(a.dtype, np.floating):
        return np.clip(a.astype(np.float64) * 32767, -32768, 32767).astype('<i2')
    if not np.issubdtype(a.dtype, np.integer):
        raise ValueError(f'Unsupported audio sample type: {a.dtype}')
    # Aria recordings commonly expose signed integer PCM. Preserve int16 amplitudes;
    # full-scale int32 PCM gets converted to PCM16 with a fixed right-shift.
    if shift:
        a = np.right_shift(a.astype(np.int64), shift)
    return np.clip(a, -32768, 32767).astype('<i2')


def export_audio(provider, sid, label, base_out, origin_ns, args):
    """Decode mic stream into a multichannel WAV + channel 0 mono WAV."""
    import numpy as np
    audio_out = base_out / 'audio'
    audio_out.mkdir(parents=True, exist_ok=True)
    config = provider.get_audio_configuration(sid)
    sample_rate = _audio_config_value(config, ('sample_rate', 'sample_rate_hz', 'sampling_rate', 'audio_sample_rate'))
    channels = _audio_config_value(config, ('num_channels', 'channel_count', 'num_audio_channels', 'channels'))
    if not sample_rate:
        sample_rate = args.audio_sample_rate
    if not sample_rate:
        raise RuntimeError('Audio sample rate unavailable. Pass --audio-sample-rate 16000 if confirmed by the recording profile.')

    total_chunks = provider.get_num_data(sid)
    # An audio data block is interleaved by microphone channel in Project Aria.
    first_block = provider.get_audio_data_by_index(sid, 0)
    first_samples = np.asarray(first_block[0].data).reshape(-1)
    first_capture_ts = getattr(first_block[1], 'capture_timestamps_ns', [])
    if not channels and len(first_capture_ts):
        channels = int(len(first_samples) // len(first_capture_ts))
    if not channels or channels < 1 or len(first_samples) % channels:
        raise RuntimeError(f'Unable to determine audio channel count: samples={len(first_samples)}, capture_timestamps={len(first_capture_ts)}, channels={channels}.')
    all_path = audio_out / f'{label}_all_channels.wav'
    mono_path = audio_out / f'{label}_channel0_for_transcription.wav'
    timing_path = audio_out / f'{label}_chunk_timestamps.csv'
    shift = _pcm16_shift(provider, sid, total_chunks)
    wav_all = wave.open(str(all_path), 'wb')
    wav_mono = wave.open(str(mono_path), 'wb')
    for writer, count in ((wav_all, channels), (wav_mono, 1)):
        writer.setnchannels(count)
        writer.setsampwidth(2)
        writer.setframerate(sample_rate)
    samples_total = 0
    first_audio_time_ns = None
    try:
        with timing_path.open('w', newline='', encoding='utf-8') as f:
            w = csv.writer(f)
            w.writerow(['chunk_index', 'device_timestamp_ns', 'relative_time_s', 'first_sample_index', 'frames_in_chunk', 'capture_timestamp_count'])
            for i in range(total_chunks):
                block = first_block if i == 0 else provider.get_audio_data_by_index(sid, i)
                samples = np.asarray(block[0].data).reshape(-1)
                if len(samples) % channels:
                    raise RuntimeError(f'Chunk {i} sample count {len(samples)} not divisible by {channels}')
                frame = samples.reshape(-1, channels)
                pcm = _pcm16(frame, shift)
                wav_all.writeframesraw(pcm.tobytes())
                wav_mono.writeframesraw(pcm[:, 0].tobytes())
                record = block[1]
                ts_list = getattr(record, 'capture_timestamps_ns', [])
                if len(ts_list):
                    device_ns = int(ts_list[0])
                else:
                    # SDK timestamps use this time domain; first timestamp should
                    # be checked against capture timestamps if available.
                    device_ns = int(provider.get_timestamps_ns(sid, TimeDomain.DEVICE_TIME)[i])
                if first_audio_time_ns is None:
                    first_audio_time_ns = device_ns
                w.writerow([i, device_ns, f'{(device_ns-origin_ns)/1e9:.9f}', samples_total, len(frame), len(ts_list)])
                samples_total += len(frame)
                if (i + 1) % 2000 == 0:
                    print(f'  {label}: {i+1:,}/{total_chunks:,} audio chunks processed', flush=True)
    finally:
        wav_all.close()
        wav_mono.close()
    result = {'status': 'ok', 'stream_label': label, 'chunks': total_chunks,
              'channels': channels, 'sample_rate_hz': sample_rate,
              'audio_frames': samples_total, 'wav_duration_s': samples_total / sample_rate,
              'first_audio_device_time_ns': first_audio_time_ns,
              'all_channels_wav': str(all_path), 'transcription_mono_wav': str(mono_path),
              'chunk_timestamps_csv': str(timing_path),
              'notes': 'Channel 0 is a transcription input, NOT a speaker-separated track. No speaker labels inferred. Chunks are concatenated; inspect timing CSV for drops/gaps.'}
    print(f'  Exported {channels}-channel WAV and mono WAV ({samples_total/sample_rate:.1f}s)')
    return result


def transcribe_mono(audio_result, out, model_name, language, origin_ns):
    from faster_whisper import WhisperModel
    wav_path = Path(audio_result['transcription_mono_wav'])
    model = WhisperModel(model_name, device='cpu', compute_type='int8')
    segments, info = model.transcribe(str(wav_path), language=language or None, vad_filter=True)
    trans_dir = out / 'transcripts'
    trans_dir.mkdir(parents=True, exist_ok=True)
    output_txt = trans_dir / 'transcript.txt'
    output_csv = trans_dir / 'transcript.csv'
    first_ns = audio_result['first_audio_device_time_ns']
    rows = 0
    with output_txt.open('w', encoding='utf-8') as tf, output_csv.open('w', newline='', encoding='utf-8') as cf:
        w = csv.writer(cf)
        w.writerow(['start_audio_s', 'end_audio_s', 'start_relative_device_s', 'end_relative_device_s', 'text', 'speaker'])
        for segment in segments:
            start = float(segment.start)
            end = float(segment.end)
            relative_start = (first_ns-origin_ns)/1e9 + start
            relative_end = (first_ns-origin_ns)/1e9 + end
            content = segment.text.strip()
            tf.write(f'[{start:09.2f} - {end:09.2f}] {content}\n')
            w.writerow([f'{start:.3f}', f'{end:.3f}', f'{relative_start:.3f}', f'{relative_end:.3f}', content, ''])
            rows += 1
    return {'status': 'ok', 'segments': rows, 'model': model_name,
            'language': info.language, 'txt': str(output_txt), 'csv': str(output_csv),
            'notes': 'Transcription approximate; blank speaker column (no diarization). Segment timings are based on a continuous WAV, so gaps in audio chunks may affect alignment.'}

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('vrs', type=Path, help='Input VRS file')
    p.add_argument('--out', type=Path, help='Directory for extracted output')
    p.add_argument('--audio-sample-rate', type=int, default=None, help='Only needed if audio sample rate not exposed by SDK; set from known profile, e.g. 16000')
    p.add_argument('--transcribe', action='store_true', help='Run optional offline-capable Whisper transcription (requires faster-whisper and model download)')
    p.add_argument('--whisper-model', default='small', help='Whisper model identifier or existing local model path (default: small)')
    p.add_argument('--language', default='en', help='Spoken language for Whisper; use empty string for autodetection')
    args = p.parse_args()
    if not args.vrs.is_file():
        p.error(f'VRS file does not exist: {args.vrs}')
    out = args.out or (args.vrs.parent / (args.vrs.stem + '_csv'))
    out.mkdir(parents=True, exist_ok=True)

    provider = data_provider.create_vrs_data_provider(str(args.vrs))
    if provider is None:
        raise RuntimeError('Cannot open VRS')
    start = provider.get_first_time_ns_all_streams(TimeDomain.DEVICE_TIME)
    by_label = {}
    for sid in provider.get_all_streams():
        try:
            label = provider.get_label_from_stream_id(sid)
        except Exception:
            continue
        if label:
            by_label[label] = sid

    report = {'source_vrs': str(args.vrs.resolve()),
              'time_domain': 'DEVICE_TIME',
              'relative_time_origin_device_ns': start,
              'notes': 'Device timestamps are not UNIX epoch. Arrays are JSON encoded inside CSV cells. Video stays in VRS; audio is additionally exported as WAV.',
              'streams': {}}
    for label, accessor_name in SENSORS.items():
        print(f'\n[{label}]', flush=True)
        sid = by_label.get(label)
        if sid is None:
            print('  Not present', flush=True)
            report['streams'][label] = {'status': 'missing'}
            continue
        accessor = getattr(provider, accessor_name, None)
        if accessor is None:
            report['streams'][label] = {'status': 'unsupported_accessor', 'method': accessor_name}
            print(f'  SDK missing {accessor_name}', flush=True)
            continue
        n = provider.get_num_data(sid)
        timestamps = provider.get_timestamps_ns(sid, TimeDomain.DEVICE_TIME)
        if len(timestamps) != n:
            print(f'  Warning: {len(timestamps)} timestamps vs {n} records')
        output_csv = out / (label.replace('-', '_') + '.csv')
        # Inspect first record to determine column names. If a field appears in
        # subsequent records only, it remains preserved in extra_fields_json.
        try:
            first_data = convert(accessor(sid, 0)) if n else {}
            first_flat = {}
            flatten('', first_data, first_flat)
            if not isinstance(first_data, dict):
                first_flat = {'value': json.dumps(first_data)}
            fieldnames = ['index', 'device_timestamp_ns', 'relative_time_s'] + list(first_flat.keys()) + ['extra_fields_json']
            written = 0
            errors = []
            with output_csv.open('w', newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                for i in range(n):
                    try:
                        t = int(timestamps[i])
                        obj = first_data if i == 0 else convert(accessor(sid, i))
                        flat = {}
                        flatten('', obj, flat)
                        if not isinstance(obj, dict):
                            flat = {'value': json.dumps(obj)}
                        row = {'index': i, 'device_timestamp_ns': t,
                               'relative_time_s': f'{(t-start)/1e9:.9f}'}
                        extras = {k: v for k, v in flat.items() if k not in fieldnames}
                        row.update({k: v for k, v in flat.items() if k in fieldnames})
                        row['extra_fields_json'] = json.dumps(extras, ensure_ascii=False) if extras else ''
                        writer.writerow(row)
                        written += 1
                    except Exception as e:
                        errors.append(f'index {i}: {type(e).__name__}: {e}')
                        if len(errors) <= 3:
                            print('  Error:', errors[-1], flush=True)
                    if (i + 1) % 100000 == 0:
                        print(f'  {i + 1:,}/{n:,} processed', flush=True)
            status = 'ok' if not errors else 'partial'
            report['streams'][label] = {'status': status, 'records_expected': n,
                                        'rows_exported': written, 'errors': len(errors),
                                        'example_errors': errors[:10],
                                        'csv': str(output_csv), 'columns': fieldnames}
            print(f'  Exported {written:,}/{n:,} rows to {output_csv.name}', flush=True)
        except Exception as e:
            report['streams'][label] = {'status': 'error', 'details': f'{type(e).__name__}: {e}'}
            print(f'  Could not export: {e}', flush=True)
    report['audio'] = {}
    mic_id = by_label.get('mic')
    if mic_id is not None:
        print('\n[microphone audio]', flush=True)
        try:
            report['audio']['mic'] = export_audio(provider, mic_id, 'mic', out, start, args)
        except Exception as e:
            report['audio']['mic'] = {'status': 'error', 'details': f'{type(e).__name__}: {e}'}
            print('  Audio export failed:', e, flush=True)
    else:
        report['audio']['mic'] = {'status': 'missing'}
    # 231-2 is unidentified by the current Aria SDK; attempt audio decoding,
    # but never label it a contact mic without verified stream metadata.
    for sid in provider.get_all_streams():
        if str(sid) != '231-2':
            continue
        print('\n[unidentified stream 231-2]', flush=True)
        try:
            report['audio']['unidentified_231_2'] = export_audio(provider, sid, 'unidentified_231_2', out, start, args)
        except Exception as e:
            report['audio']['unidentified_231_2'] = {'status': 'not_decoded', 'details': f'{type(e).__name__}: {e}'}
            print('  Could not decode unidentified stream as audio:', e, flush=True)
    if args.transcribe:
        print('\n[transcription]', flush=True)
        mic_info = report['audio'].get('mic', {})
        if mic_info.get('status') == 'ok':
            try:
                report['transcription'] = transcribe_mono(mic_info, out, args.whisper_model, args.language, start)
                print('  TXT and CSV transcripts created.', flush=True)
            except Exception as e:
                report['transcription'] = {'status': 'error', 'details': f'{type(e).__name__}: {e}'}
                print('  Transcription failed:', e, flush=True)
        else:
            report['transcription'] = {'status': 'skipped', 'reason': 'main microphone WAV unavailable'}
    else:
        report['transcription'] = {'status': 'not_requested', 'hint': 'Install faster-whisper and run with --transcribe'}
    report_path = out / 'export_report.json'
    report_path.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(f'\nFinished. CSV folder: {out}\nReport: {report_path}', flush=True)
    print('Original VRS file was not changed.', flush=True)


if __name__ == '__main__':
    main()
