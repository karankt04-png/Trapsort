import csv
from pathlib import Path

from trapsort.cli import main
from trapsort.media import find_media, group_bursts
from trapsort.motion import analyse_video


def labels(report: Path) -> dict[str, str]:
    with report.open() as fh:
        return {r["file"].split("/")[-1]: r["label"] for r in csv.DictReader(fh)}


def test_find_and_group(footage):
    items = find_media(footage)
    assert len(items) == 9
    bursts = group_bursts([i for i in items if i.kind == "image"])
    assert sorted(len(b.items) for b in bursts) == [1, 3, 3]


def test_video_motion(footage):
    vids = footage / "DCIM" / "100MEDIA"
    assert analyse_video(vids / "ANIMAL01.MP4").motion
    assert not analyse_video(vids / "EMPTY01.MP4").motion


def test_cli_sorts_and_reports(footage, tmp_path):
    out = tmp_path / "sorted"
    assert main([str(footage), "-o", str(out), "-q", "-j", "1"]) == 0
    got = labels(out / "trapsort_report.csv")
    assert got["ANIMAL01.MP4"] == "motion"
    assert got["EMPTY01.MP4"] == "empty"
    assert [got[f"IMG_{i:04d}.JPG"] for i in (1, 2, 3)] == ["empty"] * 3
    assert [got[f"IMG_{i:04d}.JPG"] for i in (4, 5, 6)] == ["motion"] * 3
    assert got["IMG_0007.JPG"] == "review"
    assert (out / "motion" / "DCIM" / "100MEDIA" / "ANIMAL01.MP4").exists()
    assert (out / "empty" / "DCIM" / "100MEDIA" / "EMPTY01.MP4").exists()
    # Originals untouched in copy mode.
    assert (footage / "DCIM" / "100MEDIA" / "ANIMAL01.MP4").exists()


def test_report_only_and_parallel(footage, tmp_path):
    out = tmp_path / "r"
    assert main([str(footage), "-o", str(out), "-m", "none", "-q", "-j", "2"]) == 0
    assert not (out / "motion").exists()
    assert labels(out / "trapsort_report.csv")["ANIMAL01.MP4"] == "motion"


def test_output_inside_source_is_skipped(footage, tmp_path):
    out = footage / "_sorted"
    try:
        assert main([str(footage), "-o", str(out), "-q", "-j", "1"]) == 0
        assert main([str(footage), "-o", str(out), "-m", "none", "-q", "-j", "1"]) == 0
        assert len(labels(out / "trapsort_report.csv")) == 9
    finally:
        import shutil
        shutil.rmtree(out)
