# A 300 kV DC gun with two solenoids and a buncher. The numbers are illustrative; they
# are not the design of any machine.
using TimePad, Random

const INJECTOR = let
    gap = 0.05
    gun = RFField(AxisMap(z -> 1 / (1 + exp((z - gap) / 0.004)), 0.0, 0.15); scale=-300e3 / gap, freq=0.0)
    cell = AxisMap(z -> exp(-(z / 0.03)^2), -0.12, 0.12)
    Beamline(:gun => gun,
             :sol1 => SolenoidField(; b0=0.0340, length=0.08, radius=0.04, center=0.22),
             :buncher => RFField(cell; scale=1.0e6, freq=400e6, phase=0.0, zedge=0.62),
             :sol2 => SolenoidField(; b0=0.0300, length=0.08, radius=0.04, center=0.95);
             aperture=0.03)
end
const CATHODE = Cathode(cathode_beta(0.15); zimage=0.1)

injector_bunch(n; charge=300e-12, seed=1) =
    cathode_bunch(Xoshiro(seed), n; charge, radius=3e-3, duration=100e-12, mte=0.15)

function injector(n=5000; grid=(24, 24, 24), zstop=1.4, line=INJECTOR, kw...)
    bunch = injector_bunch(n)
    plan = plan_steps(line, bunch; zstop, dz=3e-3, cathode=CATHODE)
    return Simulation(line, plan; spacecharge=SpaceCharge(; grid), cathode=CATHODE, kw...)
end
