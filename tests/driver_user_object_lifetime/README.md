# How long user objects live

Spark A GB10 gate 1838 captured two identical 7,459-byte traces under CUDA 13.5.79: 42 short programs, each with the Driver and the Runtime.
After every step the trace has the result and how often each destructor ran. `check.py` runs the same programs on a model that counts
references, and refuses a program that uses an object after its end.

- A clone, a child graph and an executable graph hold references of their own. The base gave them none, so a destructor could run, and free
  its memory, while an executable graph still needed it.
- An update of an executable graph, or of a child graph in it, takes the references of the new graph and gives up the old ones. An update
  that fails changes nothing.
- The destructor runs when the count becomes exactly zero. After a release of more than there is, the count is below zero and it does not run.
- A graph can release more than it holds. The object loses the full count, and gets the difference back when the graph ends.
- Counts above INT_MAX are refused, except as the first count of an object. An object needs a destructor.

A GB10 runs destructors in a thread of its own, so the native probe waits 40 ms after each step. The emulator runs them before the call returns.
