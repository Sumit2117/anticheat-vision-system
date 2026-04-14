"""
Validation Results Analyzer for AntiCheat Vision System.

Analyzes CSV output from validate_video.py and provides statistics
on detection accuracy and frequency.
"""

import os
import csv
import argparse
from collections import defaultdict, Counter
from datetime import datetime

def analyze_csv(csv_path: str) -> dict:
    """
    Analyze a validation CSV file and return statistics.

    Args:
        csv_path: Path to the CSV file

    Returns:
        Dictionary of statistics
    """
    if not os.path.exists(csv_path):
        return {"error": f"File not found: {csv_path}"}

    events = []
    with open(csv_path, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            events.append({
                'frame': int(row['Frame']),
                'timestamp': float(row['Timestamp_sec']),
                'track_id': row['Track_ID'],
                'behaviors': row['Behaviors'].split(';') if row['Behaviors'] else [],
                'confidence': float(row['Confidence']) if row['Confidence'] else 0.0,
                'snapshot': row['Snapshot_Path']
            })

    if not events:
        return {"error": "No events found in CSV"}

    # Calculate statistics
    total_events = len(events)
    behavior_counts = Counter()
    for e in events:
        for b in e['behaviors']:
            behavior_counts[b] += 1

    # Track ID stability analysis
    track_ids = set()
    for e in events:
        if e['track_id']:
            track_ids.add(e['track_id'])

    # Events per track
    events_per_track = defaultdict(int)
    for e in events:
        if e['track_id']:
            events_per_track[e['track_id']] += 1

    # Proximity pair analysis
    proximity_pairs = set()
    for e in events:
        if 'proximity_cheating' in e['behaviors']:
            # Track IDs for proximity aren't stored directly, but we can see patterns
            pass

    # Time distribution
    if events:
        time_range = events[-1]['timestamp'] - events[0]['timestamp']
    else:
        time_range = 0

    # Events per second
    events_per_second = total_events / time_range if time_range > 0 else 0

    # Snapshot coverage
    snapshots_saved = sum(1 for e in events if e['snapshot'] and e['snapshot'] != 'None')

    return {
        'total_events': total_events,
        'behavior_breakdown': dict(behavior_counts),
        'unique_track_ids': len(track_ids),
        'track_ids': sorted(list(track_ids), key=lambda x: int(x) if x.isdigit() else x),
        'time_range_seconds': time_range,
        'events_per_second': round(events_per_second, 2),
        'snapshot_coverage': {
            'saved': snapshots_saved,
            'total': total_events,
            'percentage': round(100 * snapshots_saved / total_events, 1) if total_events > 0 else 0
        },
        'top_tracks_by_events': sorted(events_per_track.items(), key=lambda x: x[1], reverse=True)[:10]
    }


def print_report(stats: dict, video_name: str = "Video"):
    """Print a formatted report from statistics."""
    print(f"\n{'='*60}")
    print(f"VALIDATION REPORT: {video_name}")
    print(f"{'='*60}")

    if 'error' in stats:
        print(f"ERROR: {stats['error']}")
        return

    print(f"\n[SUMMARY]")
    print(f"   Total Events: {stats['total_events']}")
    print(f"   Duration: {stats['time_range_seconds']:.2f} seconds")
    print(f"   Events/Second: {stats['events_per_second']}")

    print(f"\n[BEHAVIOR BREAKDOWN]")
    for behavior, count in sorted(stats['behavior_breakdown'].items(), key=lambda x: x[1], reverse=True):
        pct = 100 * count / stats['total_events']
        print(f"   {behavior}: {count} ({pct:.1f}%)")

    print(f"\n[TRACK STABILITY]")
    print(f"   Unique Track IDs: {stats['unique_track_ids']}")
    if stats['track_ids']:
        print(f"   Track IDs: {', '.join(map(str, stats['track_ids'][:20]))}{'...' if len(stats['track_ids']) > 20 else ''}")

    print(f"\n[SNAPSHOT COVERAGE]")
    print(f"   Saved: {stats['snapshot_coverage']['saved']}/{stats['snapshot_coverage']['total']} ({stats['snapshot_coverage']['percentage']}%)")

    print(f"\n[TOP TRACKS BY EVENTS]")
    for track_id, count in stats['top_tracks_by_events']:
        print(f"   Track {track_id}: {count} events")

    # Analysis warnings
    warnings = []
    if stats['events_per_second'] > 5:
        warnings.append("[!] High event rate - may indicate excessive false positives")
    if stats['unique_track_ids'] > 50:
        warnings.append("[!] Many track IDs - tracking may be unstable")
    if 'proximity_cheating' in stats['behavior_breakdown'] and stats['behavior_breakdown']['proximity_cheating'] > stats['total_events'] * 0.5:
        warnings.append("[!] Proximity dominates - consider adjusting threshold")

    if warnings:
        print(f"\n[WARNINGS]")
        for w in warnings:
            print(f"   {w}")

    print(f"\n{'='*60}")


def main():
    parser = argparse.ArgumentParser(description="Analyze validation CSV results")
    parser.add_argument("csv_path", type=str, help="Path to CSV file or directory")
    parser.add_argument("--output", type=str, default=None, help="Output file for summary")
    args = parser.parse_args()

    path = args.csv_path

    if os.path.isdir(path):
        # Analyze all CSV files in directory
        csv_files = [f for f in os.listdir(path) if f.endswith('.csv')]
        if not csv_files:
            print(f"No CSV files found in {path}")
            return

        for csv_file in sorted(csv_files):
            csv_path = os.path.join(path, csv_file)
            stats = analyze_csv(csv_path)
            print_report(stats, csv_file.replace('_results.csv', ''))
    else:
        # Analyze single file
        stats = analyze_csv(path)
        video_name = os.path.basename(path).replace('_results.csv', '')
        print_report(stats, video_name)


if __name__ == "__main__":
    main()