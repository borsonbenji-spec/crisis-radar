from typer.testing import CliRunner

from crisis_radar.cli import app

runner = CliRunner()


def test_help_lists_all_commands():
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    for cmd in ("fetch", "build", "train", "backtest", "predict", "report"):
        assert cmd in result.output


def test_unimplemented_command_exits_nonzero():
    result = runner.invoke(app, ["train"])
    assert result.exit_code == 2
