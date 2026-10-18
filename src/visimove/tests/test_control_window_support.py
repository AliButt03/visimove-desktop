from visimove.config import load_config
from visimove.pipeline.realtime_pipeline import RealtimePipelineConfig, RealtimeVisiMovePipeline


def test_control_command_is_read_once_and_deleted(tmp_path) -> None:
    control = tmp_path / "control.txt"
    pipeline = object.__new__(RealtimeVisiMovePipeline)
    pipeline.config = RealtimePipelineConfig(control_file=str(control))
    assert pipeline._take_control_command(1.0) is None
    control.write_text("stop\n", encoding="utf-8")
    assert pipeline._take_control_command(1.1) is None  # polled at most every 0.3 s
    assert pipeline._take_control_command(1.5) == "stop"
    assert not control.exists()


def test_user_config_overrides_only_when_env_set(tmp_path, monkeypatch) -> None:
    user = tmp_path / "user.yaml"
    user.write_text("cursor:\n  dwell_time_ms: 2000\n", encoding="utf-8")
    base = load_config("config/default.yaml")["cursor"]["dwell_time_ms"]
    monkeypatch.setenv("VISIMOVE_USER_CONFIG", str(user))
    assert load_config("config/default.yaml")["cursor"]["dwell_time_ms"] == 2000
    monkeypatch.delenv("VISIMOVE_USER_CONFIG")
    assert load_config("config/default.yaml")["cursor"]["dwell_time_ms"] == base
