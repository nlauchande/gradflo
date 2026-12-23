"""An example gate: the work goes back unless it has tests, and they pass.

A gate belongs to an arm. It runs after each attempt, gets the workspace as its
argument, and prints a JSON object on its last line:

    {"pass": true or false, "feedback": "what to fix", "cost_usd": 0.0}

When it says no, the agent is called again in the same workspace, with the
task and the feedback. `cost_usd` is for a gate that calls a model itself.
It must not use the hidden tests: that would hand the agent the answers.
"""

import json
import subprocess
import sys

result = subprocess.run([sys.executable, "-m", "unittest"], cwd=sys.argv[1],
                        capture_output=True, text=True, timeout=60)
if result.returncode == 0:
    feedback = ""
elif result.returncode == 5:  # what unittest answers when there are no tests
    feedback = "There are no tests. Add some in files named test_*.py, and make them pass."
else:
    feedback = "The tests fail:\n" + result.stderr[-1500:]
print(json.dumps({"pass": result.returncode == 0, "feedback": feedback}))
