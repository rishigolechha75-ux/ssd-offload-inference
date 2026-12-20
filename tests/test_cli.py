import json

from ssdinfer.__main__ import main


def test_simulate(capsys):
    main(["simulate", "--blocks", "36", "--cache", "18", "--passes", "50"])
    out = json.loads(capsys.readouterr().out)
    assert out["lru"] == 0.0 and out["pin"] > 0.45 and out["belady"] >= out["pin"]


def test_convert_and_plan(tiny_hf, tmp_path, capsys):
    hf_dir, _ = tiny_hf
    main(["convert", "--hf", str(hf_dir), "--out", str(tmp_path / "m"), "--dtype", "int8"])
    conv = json.loads(capsys.readouterr().out)
    assert conv["blocks"] == 6 and conv["dtype"] == "int8"
    main(["plan", "--model", str(tmp_path / "m"), "--ram-mb", "1000", "--disk-gbps", "5", "--compute-ms", "10"])
    plan = json.loads(capsys.readouterr().out)
    assert plan["cache_blocks"] == 6 and plan["predicted_step_ms"] == 10.0
    main(["plan", "--model", str(tmp_path / "m"), "--ram-mb", "0"])
    assert json.loads(capsys.readouterr().out)["cache_blocks"] == 0


def test_disk_bench(tiny_dirs, capsys):
    main(["disk-bench", "--model", str(tiny_dirs["float32"]), "--passes", "1"])
    out = json.loads(capsys.readouterr().out)
    assert out["uncached"]["gbps_per_pass"][0] > 0


def test_generate_accepts_every_policy(tiny_hf, tiny_dirs, capsys, monkeypatch):
    import ssdinfer.__main__ as cli
    from ssdinfer.cache import POLICIES

    class Tok:
        def __call__(self, text):
            return {"input_ids": [3, 1, 4, 1, 5]}

        def decode(self, ids):
            return " " + " ".join(str(int(i)) for i in ids)

    monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", lambda *a, **k: Tok())
    monkeypatch.setattr(cli, "_resolve_hf", lambda name: name)
    outs = set()
    for pol in POLICIES:
        main(["generate", "--model", str(tiny_dirs["float32"]), "--tokenizer", "x", "--prompt", "p",
              "--policy", pol, "--cache-blocks", "3", "--max-new-tokens", "4"])
        outs.add(capsys.readouterr().out)
    assert len(outs) == 1
