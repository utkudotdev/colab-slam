from dataclasses import dataclass


@dataclass
class Se2:
    x: float
    y: float
    theta: float


@dataclass
class Se22:
    x: float
    y: float
    theta: float
    vx: float
    vy: float
    omega: float


# TODO
# 1. One backing vector for all variables in factor graph. Variables are a view into this vector.
#    lowkey this might not matter at all cause I get jacobian by calling factors anyways
#    and those will operate on variables
#    delta also has to be specially updated for each pose so like...
# 2. Instead of subtracting z, use distance on manifold in ADMM
# 3. Implement custom LM with custom x update on manifold
# 4. Rest of it basically stays the same. I think in factors I have to counterintuitively give
#    back a jacobian that isn't the size of the actual variables.
