# Development

Run the CPU tests from the repository root after changing code:

```bash
python -m unittest discover -s tests -p 'test_*.py' -v
```

These tests check configuration, data conversion, checkpoint handling, and inference interfaces. They do not run full-model training or operate a robot.
