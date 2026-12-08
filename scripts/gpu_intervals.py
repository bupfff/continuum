"""GPU intervals of one process from an Instruments trace (M41).

Reads xctrace's export of the `metal-gpu-intervals` table and prints one
line per interval of the process with the given pid, tab-separated: start
(ns from the trace's start), duration (ns), channel, label, command buffer id.
A labelled encoder's label reads `hw_vc_shade:hw_vc_shade`, an unlabelled
encoder's `<command buffer's label>:Blit Command 0`: command buffers are
told apart by their id. The export shares repeated values by id and ref;
both are resolved.

    xcrun xctrace export --input X.trace \
        --xpath '/trace-toc/run/data/table[@schema="metal-gpu-intervals"]' \
        --output X.xml
    python3 -I scripts/gpu_intervals.py X.xml PID
"""
import sys
import xml.etree.ElementTree as ET


def main(path, pid):
    tree = ET.parse(path)
    ids = {}
    for e in tree.iter():
        if "id" in e.attrib:
            ids[e.attrib["id"]] = e
    columns = None
    for schema in tree.iter("schema"):
        columns = [c.findtext("mnemonic") for c in schema.iter("col")]
    def col(name, default):
        return columns.index(name) if columns and name in columns else default
    k_start, k_dur = col("start", 0), col("duration", 1)
    k_channel = col("channel-name", 2)
    k_label = col("event-label", 6)
    k_proc = col("process", 10)
    k_cb = col("cmdbuffer-id", 15)
    tag = f"({pid})"
    out = sys.stdout
    for row in tree.iter("row"):
        cells = list(row)
        def val(k):
            e = cells[k]
            return ids[e.attrib["ref"]] if "ref" in e.attrib else e
        if tag not in val(k_proc).attrib.get("fmt", ""):
            continue
        label = val(k_label).attrib.get("fmt", "")
        # The label ends with the process and an address: drop them.
        cut = label.find("      (")
        if cut >= 0:
            label = label[:cut]
        label = label.strip().replace("\t", " ")
        channel = val(k_channel).attrib.get("fmt", "")
        cb = val(k_cb).text or val(k_cb).attrib.get("fmt", "")
        out.write(f"{val(k_start).text}\t{val(k_dur).text}\t{channel}\t{label}\t{cb}\n")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
