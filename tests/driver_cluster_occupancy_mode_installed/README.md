# Installed Driver cluster occupancy mode refusal

The public Driver queries are replayed from a relocated installation. Job
170 supplies the Runtime occupancy reference: all 36 explicit attribute-17
rows return invalid value and preserve the result for both queries. The
replay also checks four legal rows with the mode omitted (implicit width
at zero shared memory and explicit width two above the shared limit), two
sentinels, surrounding guards and a planted overwrite on refusal.

The fixture uses the CUDA 13.5 ABI representation of attribute 17 because
the installed Driver header does not yet expose its enum name or value
member. Comparison covers status and output. The Runtime last-error and
launch columns in job 170 are outside this Driver fixture.
