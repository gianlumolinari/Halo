"""Run the two cycler comparisons offline with an installed Halo checkout."""
from halo import cycler_study, workflows


def main():
    print("Ross & Roberts-Tsoukkas (2026), Table I • printed initial conditions")
    print("μ           class      sp ref    sp Halo     sv ref    sv Halo    half defect")
    for i, (mu, klass, _, _, _, sp, sv) in enumerate(cycler_study.cases):
        orbit = cycler_study.printed(i)
        print(f"{mu:10.8f}  {str(klass):8}  {sp:8.4f}  {orbit.nu:9.6f}  "
              f"{sv:8.4f}  {orbit.nu_z:9.6f}  {orbit.defect:10.2e}")

    print("\nAAS 25-621 • Earth–Moon (2,1) • local planar stability interval")
    result = workflows.cycler_experiment("window", progress=lambda *_: None)
    ref = result["mid"]
    print("x0                    vy0                   C                     T [TU]         sp          Δr [m]")
    for q in result["samples"]:
        dr = (q.x1 - ref.x1) * q.model.lstar * 1000
        print(f"{q.x0:.16f}    {q.vy0:.16f}    {q.C:.15f}    {q.period:.9f}  {q.nu:+.6f}  {dr:+.5f}")
    span = abs(result["hi"].x1 - result["lo"].x1) * ref.model.lstar * 1000
    print(f"Far-side span {span:.4f} m. Table 3 lists 4.23 km. Branch correspondence is unresolved.")


if __name__ == "__main__":
    main()
