# AI Disclosure: Module 4 Assignment (Dhanush, DA24B019)

## 1. Tools used

- **Claude** (Anthropic), used as a pair-programmer and learning assistant.

## 2. How the tool was used

- **Implementation:** I worked with Claude to build the four parts from the assignment specification. Claude wrote the initial code, tests, helper scripts and a draft of the report. I set up the environment on my laptop, ran every part, and checked that the results matched the requirements.
- **Debugging:** I used Claude to troubleshoot problems on my machine: a Python version incompatibility, a port conflict with one of my Docker containers, an MLflow model server that had stopped, and Ray processes left running.
- **Verification:** I tested each question myself: sending valid and invalid requests to the API, deliberately breaking the infeasible-delivery rule to confirm a test fails, re-running the load tests, running the promotion gate and the shadow test against both MLflow servers, running the Ray verification script, and running the smoke tests against both servers.
- **Conceptual clarification:** I used Claude to understand Little's Law and saturation, MLflow alias resolution, why SHA-256 is used instead of Python's `hash()`, and the autoscaling settings.

## 3. Impact

Claude sped up the implementation and helped me understand the concepts; all results come from real runs on my own laptop.
