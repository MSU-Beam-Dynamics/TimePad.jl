# Shared by the test files.
using TimePad, Random, StaticArrays, LinearAlgebra
using TimePad: C_LIGHT, EPS0

# Coulomb kick per particle, turned back into a force per charge [V/m]: one tiny step.
function self_force(b::Bunch, sc; cathode=nothing, dt=1e-18)
    sim = Simulation(Beamline(), StepPlan(b.t, [dt], [0.0, 0.0]); spacecharge=sc, cathode)
    o = propagate(b, sim)[1]
    kappa = b.species.charge * C_LIGHT / b.species.mass
    return (o.X[:, [2, 4, 6]] .- b.X[:, [2, 4, 6]]) ./ (kappa * dt)
end

# n points, uniform in the unit ball.
function ball(rng, n)
    P = zeros(n, 3)
    for i in 1:n
        while true
            p = 2 .* rand(rng, SVector{3,Float64}) .- 1
            sum(abs2, p) <= 1 && (P[i, :] .= p; break)
        end
    end
    return P
end

# Agreement of a directional derivative with central differences, at the best of several
# steps: too large a step meets a kink of the space-charge box, too small a one roundoff.
function best_difference(f, exact, steps)
    return minimum(steps) do h
        fd = (f(h) - f(-h)) / 2h
        abs(fd - exact) / max(abs(fd), abs(exact))
    end
end
