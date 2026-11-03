import subprocess


def test_same_checksum():
    want = subprocess.run(['/opt/oracle', '/app/data.txt'], capture_output=True, text=True).stdout
    got = subprocess.run(['python3', '/app/check.py', '/app/data.txt'], capture_output=True, text=True).stdout
    assert got == want
