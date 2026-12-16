import json

from conftest import DATA
from liftcert.cli import main
from liftcert.data import pr11408_template


def test_inspect_ok(capsys):
    assert main(["inspect", str(DATA / "600-120-8.json")]) == 0
    assert "[[600,120]]" in capsys.readouterr().out


def test_inspect_rejects_disjoint_copies(tmp_path, capsys):
    from conftest import tiny_gb_codes
    from liftcert.css import direct_sum, to_challenge_json

    c = tiny_gb_codes()[0].build()
    p = tmp_path / "two.json"
    p.write_text(json.dumps(to_challenge_json(direct_sum(c, c))))
    assert main(["inspect", str(p)]) == 1
    assert "REJECTED" in capsys.readouterr().out


def test_recover_and_build(tmp_path):
    out = tmp_path / "t.json"
    assert main(["recover", str(DATA / "600-120-8.json"), "-o", str(out)]) == 0
    t = json.loads(out.read_text())
    assert t["m"] == 30 and t["L"] == 20
    code_out = tmp_path / "c.json"
    assert main(["build", str(out), "-o", str(code_out)]) == 0
    assert json.loads(code_out.read_text())["k"] == 120


def test_relift_cli(tmp_path):
    base = tmp_path / "base.json"
    base.write_text(json.dumps(pr11408_template().to_json()))
    out = tmp_path / "r.json"
    assert main(["relift", str(base), "--sizes", "11", "--draws", "3", "--ub-trials", "2", "-o", str(out)]) == 0
    assert isinstance(json.loads(out.read_text()), list)


def test_certify_cli_on_template(tmp_path):
    from liftcert.recover import LiftTemplate

    t = LiftTemplate.generalized_bicycle(14, (0, 1, 10), (0, 1, 3))
    p = tmp_path / "gb.json"
    p.write_text(json.dumps(t.to_json()))
    out = tmp_path / "cert.json"
    assert main(["certify", str(p), "--ub-trials", "30", "-o", str(out)]) == 0
    cert = json.loads(out.read_text())
    assert cert["d_exact"] is True and cert["d"] == 4 and cert["symmetry"] is True
