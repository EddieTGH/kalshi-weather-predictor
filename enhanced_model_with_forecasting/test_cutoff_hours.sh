#!/bin/bash
# Test script to generate training data with different cutoff hours

echo "========================================="
echo "Testing Multiple Cutoff Hours"
echo "========================================="
echo ""

# Test cutoff hours: 10 AM, 12 PM (noon), 14 PM (2 PM)
for hour in 10 12 14; do
    echo "----------------------------------------"
    echo "Running with cutoff hour: ${hour}:00"
    echo "----------------------------------------"
    python collect_enhanced_training_data.py --cutoff_hour $hour
    echo ""
    echo "✓ Completed cutoff hour $hour"
    echo ""
done

echo "========================================="
echo "✓ All cutoff hours processed!"
echo "========================================="
echo ""
echo "Output files:"
ls -lh data/cutoff_*/enhanced_training_data_cutoff_*.csv

echo ""
echo "Compare file sizes and row counts:"
for file in data/cutoff_*/enhanced_training_data_cutoff_*.csv; do
    rows=$(wc -l < "$file")
    echo "  $file: $rows rows"
done
