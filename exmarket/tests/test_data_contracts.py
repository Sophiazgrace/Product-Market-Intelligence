from exmarket.validation import run_checks

def test_hard_module1_and_module2_contracts() -> None:
    checks = {c.name: c.ok for c in run_checks()}
    assert checks["Module 1 store"] and checks["Module 1 WAPE"] and checks["Module 2 quality"]
