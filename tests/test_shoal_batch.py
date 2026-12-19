"""The batched GPU docking path, exercised with a stand-in for Shoal.

Shoal is the first program in the registry that docks a batch of ligands in
one process, so this module covers the batch contract as well as the engine:
that each score reaches the ligand it belongs to, that two collections
holding the same ligand name in one batch stay distinct, and that one ligand
the engine cannot dock does not discard the rest of its batch.

No OpenCL device is needed. The stand-in in `fixture_shoal.py` writes the
same summary columns and output names the real engine does, and is invoked
through this interpreter so it needs no execute bit and no PATHEXT entry.
Real-engine behaviour is verified in the workbench repository, which owns
the receptor preparation and library fixtures.
"""

import csv
import subprocess
import sys
from pathlib import Path

import pytest

import afvs_run

from fixture_shoal import expected_score

FIXTURE = Path(__file__).resolve().parent / "fixture_shoal.py"

LIGAND = """REMARK  Name = {name}
ROOT
ATOM      1  C   LIG A   1       1.000   2.000   3.000  1.00  0.00     0.000 C
ENDROOT
TORSDOF 0
"""


@pytest.fixture
def scenario(tmp_path, monkeypatch):
    """A batched Shoal task laid out the way the worker lays one out."""
    monkeypatch.setattr(afvs_run, "shoal_executable", lambda tools_path: str(FIXTURE))

    inputs = tmp_path / "input-files"
    inputs.mkdir()
    receptor = inputs / "receptor.pdbqt"
    receptor.write_text("ATOM      1  N   ALA A   1       0.000   0.000   0.000\n",
                        encoding="utf-8")

    def build(ligands, options=""):
        config = inputs / "config.txt"
        config.write_text(
            f"receptor={receptor}\n"
            "center_x=15.19\ncenter_y=53.9\ncenter_z=16.9\n"
            "size_x=20.0\nsize_y=20.0\nsize_z=20.0\n" + options,
            encoding="utf-8")

        items = []
        for index, (key, collection) in enumerate(ligands):
            source = tmp_path / "library" / collection
            source.mkdir(parents=True, exist_ok=True)
            ligand = source / f"{key}.pdbqt"
            ligand.write_text(LIGAND.format(name=key), encoding="utf-8")
            output_dir = tmp_path / "out" / str(index)
            output_dir.mkdir(parents=True)
            items.append({
                'ligand_key': key,
                'ligand_path': str(ligand),
                'collection_key': collection,
                'output_dir': str(output_dir),
                'output_path': str(output_dir / "output"),
                'status': "failed",
                'log': {'reason': ""},
            })

        return {
            'items': items,
            'program': "shoal",
            'tmp_run_dir_input': str(inputs),
            'config_path': str(config),
            'tools_path': str(tmp_path / "tools"),
            'status': "failed",
        }

    return build


def run_batch(batch_item):
    command = afvs_run.docking_start_shoal(batch_item)
    finished = subprocess.run([sys.executable, *command], capture_output=True,
                              text=True, cwd=batch_item['tmp_run_dir_input'],
                              timeout=120)
    afvs_run.docking_finish_shoal(batch_item, finished)
    return finished


def test_shoal_is_registered_as_a_batched_program():
    entry = afvs_run.DOCKING_PROGRAMS['shoal']
    assert entry['ligands'] == "batch"
    assert entry['start'] is afvs_run.docking_start_shoal
    assert entry['end'] is afvs_run.docking_finish_shoal
    # Its nonzero exit means "some ligand failed", not "the batch failed".
    assert entry['partial_results'] is True


def test_every_score_reaches_its_own_ligand(scenario):
    batch_item = scenario([("lig-a", "c1"), ("lig-b", "c1"), ("lig-c", "c2")])
    finished = run_batch(batch_item)

    assert finished.returncode == 0, finished.stderr
    assert batch_item['status'] == "success"
    for item in batch_item['items']:
        assert item['status'] == "success", item['log']['reason']
        staged = Path(item['shoal_pose']).stem[: -len("_out")]
        assert item['score'] == pytest.approx(expected_score(staged))
        pose = Path(item['output_path'])
        assert pose.is_file()
        assert f"{item['score']:.3f}" in pose.read_text(encoding="utf-8")


def test_one_name_in_two_collections_stays_two_ligands(scenario):
    batch_item = scenario([("imatinib", "c1"), ("imatinib", "c2")])
    run_batch(batch_item)

    first, second = batch_item['items']
    assert first['shoal_key'] != second['shoal_key']
    assert first['shoal_pose'] != second['shoal_pose']
    assert Path(first['output_path']).read_text(encoding="utf-8") \
        != "" and Path(second['output_path']).is_file()
    assert first['status'] == second['status'] == "success"


def test_a_ligand_the_engine_refuses_does_not_sink_its_batch(scenario):
    batch_item = scenario([("good-one", "c1"), ("unscorable", "c1"), ("good-two", "c1")])
    finished = run_batch(batch_item)

    # The engine exits nonzero, and the results of the rest are still read.
    assert finished.returncode == 1
    assert batch_item['status'] == "success"
    good = [item for item in batch_item['items'] if item['ligand_key'].startswith("good")]
    bad = [item for item in batch_item['items'] if item['ligand_key'] == "unscorable"][0]
    assert [item['status'] for item in good] == ["success", "success"]
    assert bad['status'] == "failed"
    assert "Atom outside ROOT" in bad['log']['reason']
    assert not Path(bad['output_path']).exists()


def test_the_box_comes_from_the_scenario_and_exhaustiveness_does_not(scenario):
    batch_item = scenario([("lig-a", "c1")])
    command = afvs_run.docking_start_shoal(batch_item)

    assert command[command.index("--center") + 1:command.index("--center") + 4] \
        == ["15.19", "53.9", "16.9"]
    assert command[command.index("--size") + 1:command.index("--size") + 4] \
        == ["20.0", "20.0", "20.0"]
    # Shoal's search is starts and steps; its own documentation says these
    # have no numerical equivalence to Vina's exhaustiveness, so the worker
    # must not translate one into the other.
    assert "--exhaustiveness" not in command
    assert "--starts" not in command and "--steps" not in command


def test_search_settings_are_passed_through_only_when_the_scenario_sets_them(scenario):
    batch_item = scenario([("lig-a", "c1")],
                          options="starts=512\nsteps=60\nseed=7\nshoal_workers=3\n")
    command = afvs_run.docking_start_shoal(batch_item)

    assert command[command.index("--starts") + 1] == "512"
    assert command[command.index("--steps") + 1] == "60"
    assert command[command.index("--seed") + 1] == "7"
    assert command[command.index("--workers") + 1] == "3"
    assert "--batch" not in command and "--device" not in command


def test_a_configuration_without_a_box_is_refused_before_the_engine_runs(scenario):
    batch_item = scenario([("lig-a", "c1")])
    Path(batch_item['config_path']).write_text("receptor=receptor.pdbqt\n",
                                               encoding="utf-8")
    with pytest.raises(RuntimeError, match="center_x"):
        afvs_run.docking_start_shoal(batch_item)


def test_no_summary_fails_every_ligand_with_a_reason(scenario):
    batch_item = scenario([("lig-a", "c1"), ("lig-b", "c1")])
    afvs_run.docking_start_shoal(batch_item)
    finished = subprocess.CompletedProcess(args=[], returncode=0, stdout="", stderr="")

    afvs_run.docking_finish_shoal(batch_item, finished)

    assert batch_item['status'] == "failed"
    for item in batch_item['items']:
        assert item['status'] == "failed"
        assert item['log']['reason'] == "Shoal wrote no score summary"


def test_a_pose_the_engine_promised_but_did_not_write_is_reported(scenario):
    batch_item = scenario([("lig-a", "c1")])
    run_batch(batch_item)
    # Rewrite history: the summary claims a pose that is not on disk.
    item = batch_item['items'][0]
    item['status'] = "failed"
    item['log']['reason'] = ""
    summary = Path(batch_item['shoal_summary'])
    rows = list(csv.DictReader(summary.read_text(encoding="utf-8").splitlines()))
    rows[0]['pose_path'] = str(summary.parent / "not-written.pdbqt")
    Path(batch_item['shoal_output_dir'], item['shoal_pose']).unlink()
    with summary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    afvs_run.docking_finish_shoal(batch_item, subprocess.CompletedProcess([], 0, "", ""))

    assert item['status'] == "failed"
    assert item['log']['reason'] == "Shoal reported a pose it did not write"
