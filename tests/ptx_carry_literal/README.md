# Literal zero in carry consumers

The source uses the literal-zero form emitted by libcu++ for unsigned
add/subtract overflow. It records the low result and the full high word
after consuming the carry or borrow. Borrow is represented by an all-ones
high word. Two invalid instructions still fail closed.

The frozen GB10 captures cover 65,536 input pairs and a second-input
fault. The independent Python oracle checks the complete output word
for addition and subtraction before freezing the digests.
