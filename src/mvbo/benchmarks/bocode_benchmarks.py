
import warnings

import torch
from scipy.stats import qmc

from botorch.test_functions.synthetic import Branin, Hartmann, Rastrigin, Shekel, StyblinskiTang

from mvbo.benchmarks.benchmark_registry import get_benchmark

warnings.filterwarnings("ignore")

# --- Optional engineering-design library (private fork; not on PyPI) ---
try:
    from OptBenckmarkLibrary.test_functions.WeldedBeam import WeldedBeam
    from OptBenckmarkLibrary.test_functions.PressureVessel import PressureVessel
    from OptBenckmarkLibrary.test_functions.ReinforcedConcreteBeam import ReinforcedConcreteBeam
    _HAVE_OPT_LIB = True
except ImportError:
    WeldedBeam = PressureVessel = ReinforcedConcreteBeam = None  # type: ignore[assignment]
    _HAVE_OPT_LIB = False

# --- Optional COCO experimentation framework (cocoex; not on PyPI) ---
try:
    import cocoex  # type: ignore[import-not-found]
    _HAVE_COCOEX = True
except ImportError:
    cocoex = None  # type: ignore[assignment]
    _HAVE_COCOEX = False


def _missing_dep_problem(name: str, dep: str):
    """Return a Problem-shaped object that raises a clear error when used."""
    msg = (
        f"Benchmark {name!r} requires the optional dependency {dep!r}, which "
        "is not installed in this environment. See the Install section of README.md "
        "for install instructions."
    )

    def _raise(*_args, **_kwargs):
        raise ImportError(msg)

    return Problem(
        name=name,
        evaluate=_raise,
        cont_idxs=[0],
        cont_bounds=[[0.0, 1.0]],
        disc_idxs=[],
        disc_vals=[],
        flags={"missing_dep"},
        notes=msg,
    )


def _batched_eval_from_single_point_benchmark(name):
    """Wrap BaseBenchmark.__call__(x: (d,)) -> float to batched tensor API."""
    benchmark = get_benchmark(name)

    def evaluate(X):
        vals = [benchmark(x.detach().cpu()) for x in X]
        return torch.tensor(vals, dtype=torch.float32, device=X.device).unsqueeze(1)

    return evaluate



class Problem:
    # Maximization problem, primarily for mixed-variable problems

    def __init__(self, *, name, evaluate, cont_idxs, cont_bounds, disc_idxs, disc_vals, 
            optimal=None, constraints=None, constrained_optimal=None, flags=None, notes=None,
            optimal_loc=None):
        assert len(cont_idxs) == len(cont_bounds), f"{len(cont_idxs)} != {len(cont_bounds)}"
        assert len(disc_idxs) == len(disc_vals)
        assert set(cont_idxs).isdisjoint(set(disc_idxs))

        self.name = name
        self.evaluate = evaluate
        self.cont_idxs = cont_idxs
        self.cont_bounds = torch.tensor(cont_bounds, dtype=torch.float32)
        self.disc_idxs = disc_idxs
        self.disc_vals = [torch.sort(torch.tensor(vals, dtype=torch.float32))[0] for vals in disc_vals]
        self.optimal = optimal
        self.optimal_loc = torch.tensor(optimal_loc, dtype=torch.float32) if optimal_loc else None

        self.constraints = constraints
        self.constrained_optimal = constrained_optimal

        self.flags = flags or []
        self.__add_flags()
        self.notes = notes

        self.dim = len(cont_idxs) + len(disc_idxs)
        self.bounds = self._calc_bounds()

    def sample(self, num_samples, cont_sampling="random", mixed_sampling="random", bounds=(None, None)):
        X = torch.zeros((num_samples, self.dim))

        lower_bound, upper_bound = bounds
        if lower_bound is not None and upper_bound is not None:
            X = torch.rand((num_samples, self.dim), device=lower_bound.device) * (upper_bound - lower_bound) + lower_bound
            return self.scaling(X)

        # Sample continuous variables
        if len(self.cont_idxs) > 0:
            if cont_sampling == "random":
                X[:, self.cont_idxs] = torch.rand((num_samples, len(self.cont_idxs)))
            elif cont_sampling == "lhs":
                X[:, self.cont_idxs] = torch.tensor(qmc.LatinHypercube(d=len(self.cont_idxs)).random(num_samples), dtype=torch.float32)
            elif cont_sampling == "sobol":
                X[:, self.cont_idxs] = torch.tensor(qmc.Sobol(d=len(self.cont_idxs)).random(num_samples), dtype=torch.float32)
            X[:, self.cont_idxs] = X[:, self.cont_idxs] * (self.cont_bounds[:, 1] - self.cont_bounds[:, 0]) + self.cont_bounds[:, 0]
        
        # Sample discrete variables
        for i, idx in enumerate(self.disc_idxs):
            if mixed_sampling == "random":
                X[:, idx] = self.disc_vals[i][torch.randint(0, len(self.disc_vals[i]), (num_samples,))]
            elif mixed_sampling == "evenly": # trys to sample similar number of samples from each discrete value
                X[:, idx] = self.disc_vals[i][torch.randperm(num_samples) % len(self.disc_vals[i])]

        return X

    def sample_continuous(self, num_samples, sampling="random"):
        if sampling == "random":
            X = torch.rand((num_samples, self.dim))
        elif sampling == "lhs":
            X = torch.tensor(qmc.LatinHypercube(d=self.dim).random(num_samples), dtype=torch.float32)
        elif sampling == "sobol":
            X = torch.tensor(qmc.Sobol(d=self.dim).random(num_samples), dtype=torch.float32)
        X = X * (self.bounds[:, 1] - self.bounds[:, 0]) + self.bounds[:, 0]
        return X

    def sample_sobol(self, num_samples):
        X = torch.tensor(qmc.Sobol(d=self.dim).random(num_samples), dtype=torch.float32)
        return self.scaling(X)

    def scaling(self, X):
        ## scaling from [0, 1] to X 
        scaled_X = torch.zeros_like(X)
        X = X.clamp(0, 1)
        for i, idx in enumerate(self.cont_idxs):
            scaled_X[:, idx] = X[:, idx] * (self.cont_bounds[i][1] - self.cont_bounds[i][0]) + self.cont_bounds[i][0]
        for i, idx in enumerate(self.disc_idxs):
            vals = self.disc_vals[i]
            min_val, max_val = min(vals), max(vals)
            scaled_X[:, idx] = X[:, idx] * (max_val - min_val) + min_val
            diffs = torch.abs(scaled_X[:, idx].unsqueeze(1).detach().cpu() - vals.unsqueeze(0))  # (batch_size, num_disc_vals)
            nearest = torch.argmin(diffs, dim=1)
            scaled_X[:, idx] = vals[nearest]
        return scaled_X

    def unscaling(self, X):
        ## scaling from X to [0, 1]
        unscaled_X = torch.zeros_like(X)
        for i, idx in enumerate(self.cont_idxs):
            unscaled_X[:, idx] = (X[:, idx] - self.cont_bounds[i][0]) / (self.cont_bounds[i][1] - self.cont_bounds[i][0])
        for i, idx in enumerate(self.disc_idxs):
            min_val, max_val = min(self.disc_vals[i]), max(self.disc_vals[i])
            unscaled_X[:, idx] = (X[:, idx] - min_val) / (max_val - min_val)
        return unscaled_X

    def scaling_continuous(self, X):
        ## scaling from [0, 1] to X, without discrete snapping
        scaled_X = torch.zeros_like(X)
        X = X.clamp(0, 1)
        scaled_X = X * (self.bounds[:, 1] - self.bounds[:, 0]) + self.bounds[:, 0]
        return scaled_X

    def verify(self):
        # returns if the given optimal location is a valid input and if its evaluation matches the given optimal value
        # TODO: check if satisfies constraints
        if self.optimal_loc is None:
            return

        X = torch.tensor(self.optimal_loc, dtype=torch.float32).unsqueeze(0)
        eval_optimal = self.evaluate(X).item()

        in_cont_bounds = torch.all(X[:, self.cont_idxs] >= self.cont_bounds[:, 0]) and torch.all(X[:, self.cont_idxs] <= self.cont_bounds[:, 1])
        in_disc_vals = torch.all(torch.tensor([torch.any(X[:, idx] == val) for idx, val in zip(self.disc_idxs, self.disc_vals)]))
        
        is_valid = in_cont_bounds and in_disc_vals
        is_optimal = abs(self.optimal - eval_optimal) < 1e-4

        if not is_valid:
            print(f"{self.name} is not valid: {self.optimal_loc} not in cont/disc bounds")
        if not is_optimal:
            print(f"{self.name} is not optimal: true {self.optimal} != eval {eval_optimal}")

    def __add_flags(self):
        self.flags = set(self.flags)
        if self.constraints:
            self.flags.add("constrained")
        if self.optimal:
            self.flags.add("has_optimal")
        if self.constrained_optimal:
            self.flags.add("has_constrained_optimal")
        if len(self.cont_idxs) == 0:
            self.flags.add("discrete")
        if len(self.disc_idxs) == 0:
            self.flags.add("continuous")
        if len(self.disc_idxs) > 0 and len(self.cont_idxs) > 0:
            self.flags.add("mixed")

    def __str__(self):
        return f"{self.name}\n(d={self.dim}: cont={len(self.cont_idxs)}, disc={len(self.disc_idxs)})"

    def _calc_bounds(self):
        bounds = torch.zeros((self.dim, 2))
        for i, idx in enumerate(self.cont_idxs):
            bounds[idx, 0] = self.cont_bounds[i, 0]
            bounds[idx, 1] = self.cont_bounds[i, 1]
        for i, idx in enumerate(self.disc_idxs):
            bounds[idx, 0] = self.disc_vals[i][0]
            bounds[idx, 1] = self.disc_vals[i][-1]
        return bounds
        



def Branin_(X):
    return -Branin()(X).view(-1, 1)

branin = Problem(
    name="Branin",
    evaluate=Branin_,
    cont_idxs=[0],
    cont_bounds=[[-5, 10]],
    disc_idxs=[1],
    disc_vals=[[0, 5, 10, 15]],
    optimal=-2.79118,
    optimal_loc=[-2.6195, 10],
    flags = {"lit", "synthetic"}
)

def Goldstein(X):
    # Optimal: (0, -1) -> -3
    fx = ((1 + (X[:,0] + X[:,1] +1)**2 
          * (19 - 14*X[:,0] + 3*X[:,0]**2 -14*X[:,1]
             +6*X[:,0]*X[:,1] + 3*X[:,1]**2
            )
         ) *
         (
             30 + (2*X[:,0] - 3*X[:,1])**2
             * (18- 32*X[:,0] + 12*X[:,0]**2 + 48*X[:,1]
                -36*X[:,0]*X[:,1] + 27*X[:,1]**2
               )
         ))
    return -fx.reshape(-1, 1)

goldstein = Problem(
    name="Goldstein",
    evaluate=Goldstein,
    cont_idxs=[0],
    cont_bounds=[[-2, 2]],
    disc_idxs=[1],
    disc_vals=[[-2, -1, 0, 1, 2]],
    optimal=-3.0,
    optimal_loc=[0, -1],
    flags = {"lit", "synthetic"}
)

hartmann = Problem(
    name="Hartmann",
    evaluate=lambda x: -Hartmann()(x).view(-1, 1),
    cont_idxs=[0, 1, 2, 3],
    cont_bounds=[[0.0, 1.0]]*4,
    disc_idxs=[4, 5],
    disc_vals=[[0.35, 0.257, 0.477, 0.312, 0.657], [0.150, 0.657, 0.512, 0.741]],
    optimal=3.32236801141551,
    optimal_loc=[0.202, 0.150, 0.477, 0.275, 0.312, 0.657],
    flags = {"lit", "synthetic"},
)

def GearTrain(X):
    # Integer Opt for Mech problems: https://asmedigitalcollection.asme.org/mechanicaldesign/article/112/2/223/417355
    return -((1/6.931 - (X[:,0]*X[:,1])/(X[:,2]*X[:,3]))**2).reshape(-1, 1)

gear_train = Problem(
    name="GearTrain",
    evaluate=GearTrain,
    cont_idxs=[],
    cont_bounds=[],
    disc_idxs=[0, 1, 2, 3],
    disc_vals=[list(range(12, 61))]*4,
    optimal=-0.0,
    flags = {"lit", "engineering"}
)

def EulerBernoulliBeamBending(X):
    # Optimal: (0.0, 0.43, 0.380) -> -1.287*10^3
    # BO comparison paper: https://amses-journal.springeropen.com/articles/10.1186/s40323-022-00218-8
    E = 600
    P = 600
    alpha = 60

    x1, x2, x3 = X[:, 0], X[:, 1], X[:, 2]

    L = 10 + 10 * x1
    S = 1 + x2
    I = x3
    
    D = P * L ** 3 / (3 * E * S**2 * I)
    y = D + alpha * L * S
    return -y.reshape(-1, 1)

euler = Problem(
    name="Euler",
    evaluate=EulerBernoulliBeamBending,
    cont_idxs=[0, 1],
    cont_bounds=[[0, 1]]*2,
    disc_idxs=[2],
    disc_vals=[[0.083, 0.139, 0.380, 0.080, 0.133, 0.363, 0.086, 0.136, 0.360, 0.092, 0.138, 0.369]],
    optimal=-1.287*10**3,
    flags = {"lit", "engineering"}
)

if _HAVE_OPT_LIB:
    weldedbeam = Problem(
        name="WeldedBeam",
        evaluate=lambda x: WeldedBeam(x.cpu())[1].to(x.device),
        cont_idxs=[2, 3],
        cont_bounds=[[0.1, 10], [0.1, 5]],
        disc_idxs=[0, 1],
        disc_vals=[torch.arange(0.125, 5, 0.0065), torch.arange(0.1, 10, 0.0065)],
        constraints=lambda x: WeldedBeam(x.cpu())[0].to(x.device),
        flags={"lit", "engineering"}
    )

    pressurevessel = Problem(
        name="PressureVessel",
        evaluate=lambda x: PressureVessel(x.cpu())[1].to(x.device),
        cont_idxs=[2, 3],
        cont_bounds=[[10, 200]]*2,
        disc_idxs=[0, 1],
        disc_vals=[0.0625*torch.arange(0, 100), 0.0625*torch.arange(0, 100)],
        constraints=lambda x: PressureVessel(x.cpu())[0].to(x.device),
        flags={"lit", "engineering"}
    )

    reinforcedconcretebeam = Problem(
        name="ReinforcedConcreteBeam",
        evaluate=lambda x: ReinforcedConcreteBeam(x.cpu())[1].to(x.device),
        cont_idxs=[0, 2],
        cont_bounds=[[0.2, 15], [5, 10]],
        disc_idxs=[1],
        disc_vals=[list(range(28, 41))],
        constraints=lambda x: ReinforcedConcreteBeam(x.cpu())[0].to(x.device),
        flags={"lit", "engineering"}
    )
else:
    weldedbeam = _missing_dep_problem("WeldedBeam", "OptBenckmarkLibrary")
    pressurevessel = _missing_dep_problem("PressureVessel", "OptBenckmarkLibrary")
    reinforcedconcretebeam = _missing_dep_problem("ReinforcedConcreteBeam", "OptBenckmarkLibrary")


cocabo_ackley5_mixed = Problem(
    name="CoCaBO-Ackley5Mixed",
    evaluate=_batched_eval_from_single_point_benchmark("ackley5_mixed"),
    cont_idxs=[0, 1, 2],
    cont_bounds=[[-1, 1], [-1, 1], [-1, 1]],
    disc_idxs=[3, 4],
    disc_vals=[[0, 1], [0, 1]],
    optimal=0.0,
    flags={"lit", "synthetic", "categorical"},
)

cocabo_rosenbrock5_mixed = Problem(
    name="CoCaBO-Rosenbrock5Mixed",
    evaluate=_batched_eval_from_single_point_benchmark("rosenbrock5_mixed"),
    cont_idxs=[0, 1, 2],
    cont_bounds=[[-2, 2], [-2, 2], [-2, 2]],
    disc_idxs=[3, 4],
    disc_vals=[[0, 1, 2, 3], [0, 1, 2, 3]],
    optimal=0.0,
    flags={"lit", "synthetic", "categorical"},
)


shekel = Problem(
    name="Shekel",
    evaluate=lambda x: -Shekel()(x).view(-1, 1),
    cont_idxs=[2, 3],
    cont_bounds=[[0, 10], [0, 10]],
    disc_idxs=[0, 1],
    disc_vals=[range(11), range(11)],
    optimal=10.536,
    flags = {"lit", "synthetic"},
    notes="Optimal (disc): (4, 4, 4, 4) -> -10.0\nFrom Hybrid Reinforcement Learning Framework for Mixed-Variable Problems (2024) - not very common"
)

styblinskitang = Problem(
    name="StyblinskiTang",
    evaluate=lambda x: -StyblinskiTang()(x).view(-1, 1),
    cont_idxs=[],
    cont_bounds=[],
    disc_idxs=list(range(10)),
    disc_vals=[[-5, -2.5, 0, 2.5, 5]]*10,
    optimal=None,
    flags = {"lit", "synthetic"},
    notes="used in some papers, need to find"
)

# truss10D = Problem(
#     name="Truss10D",
#     evaluate=lambda x: Truss10D(x)[1],
#     cont_idxs=[],
#     cont_bounds=[],
#     disc_idxs=list(range(10)),
#     disc_vals=[[
#         1.62, 1.80, 1.99, 2.13, 2.38, 2.62, 2.63, 2.88, 2.93, 3.09, 3.13, 3.38, 3.47, 3.55, 3.63, 
#         3.84, 3.87, 3.88, 4.18, 4.22, 4.49, 4.59, 4.80, 4.97, 5.12, 5.74, 7.22, 7.97, 11.50, 13.50, 
#         13.90, 14.20, 15.50, 16.00, 16.90, 18.80, 19.90, 22.00, 22.90, 26.50, 30.00, 33.50
#     ]] * 10,
#     optimal=None,
#     constraints=lambda x: Truss10D(x)[0],
#     flags = {"lit", "engineering"}
# )

# truss25D = Problem(
#     name="Truss25D",
#     evaluate=lambda x: Truss25D(x)[1],
#     cont_idxs=[],
#     cont_bounds=[],
#     disc_idxs=list(range(25)),
#     disc_vals=[[
#         0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 
#         1.7, 1.8, 1.9, 2.0, 2.1, 2.2, 2.3, 2.4, 2.6, 2.8, 3.0, 3.2, 3.4
#     ]] * 25,
#     optimal=None,
#     constraints=lambda x: Truss25D(x)[0],
#     flags = {"lit", "engineering"}
# )

def HybridRL_composition(X):
    u = X[:, 0]
    
    return torch.where(
        u == 0,
        -Rastrigin()(X[:, 1:]).view(-1, 1),
        torch.where(
            u == 1,
            -Ackley()(X[:, 1:]).view(-1, 1) + 10,
            -Shekel()(X[:, 1:]).view(-1, 1) + 20
        )
    )

hybridRL_composition = Problem(
    name="HybridRL-Composition",
    evaluate=lambda x: Shekel()(x).view(-1, 1),
    cont_idxs=[2],
    cont_bounds=[[-5, 5]],
    disc_idxs=[0, 1],
    disc_vals=[[0, 1, 2], [-1, 0, 1, 2, 3]],
    optimal=None,
    flags = {"lit", "synthetic", "categorical"},
    optimal_loc=[2, 0, 0],
    notes="From Hybrid Reinforcement Learning Framework for Mixed-Variable Problems (2024)"
)





def get_bbob_problem(problem):
    name = problem.id
    disc_idxs = list(range(problem.number_of_integer_variables))
    disc_vals = [list(range(int(problem.lower_bounds[i]), int(problem.upper_bounds[i]) + 1)) for i in disc_idxs]
    cont_idxs = list(range(problem.number_of_integer_variables, problem.number_of_variables))
    cont_bounds = [[problem.lower_bounds[i], problem.upper_bounds[i]] for i in cont_idxs]

    def bbob_evaluate(X): # <-- Doesn't work with multithreading
        return torch.tensor([-problem(x.detach().cpu().numpy()) for x in X], dtype=torch.float32).unsqueeze(1).to(X.device)

    return Problem(
        name=problem.id,
        evaluate=bbob_evaluate,
        cont_idxs=cont_idxs,
        cont_bounds=cont_bounds,
        disc_idxs=disc_idxs,
        disc_vals=disc_vals,
        optimal=None,
        flags = {"bbob", "synthetic", "lit"}
    )



bbob_5dim_problems: list = []
bbob_10dim_problems: list = []
bbob_40dim_problems: list = []

if _HAVE_COCOEX:
    suite = cocoex.Suite("bbob-mixint", "", "")
    for i in range(len(suite)):
        problem = suite[i]
        if problem.number_of_variables == 5:
            bbob_5dim_problems.append(get_bbob_problem(problem))
        if problem.number_of_variables == 10:
            bbob_10dim_problems.append(get_bbob_problem(problem))
        if problem.number_of_variables == 40:
            bbob_40dim_problems.append(get_bbob_problem(problem))


def get_bbob_instance(fn_id: int, dim: int):
    """Return the first BBOB-mixint Problem matching `fn_id` (1..24) at `dim` (5/10/40)."""
    if not _HAVE_COCOEX:
        raise ImportError(
            f"BBOB-mixint benchmarks (f{fn_id} at {dim}d) require the optional "
            "dependency 'cocoex' (COCO platform), which is not installed in "
            "this environment. See the Install section of README.md for install "
            "instructions."
        )
    table = {5: bbob_5dim_problems, 10: bbob_10dim_problems, 40: bbob_40dim_problems}
    if dim not in table:
        raise ValueError(f"BBOB-mixint dim must be 5, 10, or 40 (got {dim}).")
    # Names look like "bbob-mixint_f001_i01_d05". Match on _f<NNN>_ token.
    marker = f"_f{fn_id:03d}_"
    for p in table[dim]:
        if marker in p.name:
            return p
    raise ValueError(f"No BBOB-mixint problem found for function id {fn_id} at dim {dim}.")
    


## 1D test problems

def JumpDiscontinuity(X): 
    step = torch.where(X > 0.5, 1.0, 0.0)
    fx = -(6*X-2)**2*torch.sin(12*X-4) + 8*step
    return fx.reshape(-1, 1)

jumpdiscontinuity = Problem(
    name="JumpDiscontinuity",
    evaluate=JumpDiscontinuity,
    cont_idxs=[0],
    cont_bounds=[[-0.5, 1.5]],
    disc_idxs=[],
    disc_vals=[],
    optimal=None,
    flags = {"lit", "synthetic"},
    notes="From Gaussian Processes for Non-Differentiable Functions with Jump Discontinuities (2024)"
)

def Bump(x, loc1=0.0, height1=1.0, width1=1.0, loc2=1.0, height2=1.0, width2=1.0):
    bump1 = height1 * torch.exp(-((x - loc1) / width1) ** 2)
    bump2 = height2 * torch.exp(-((x - loc2) / width2) ** 2)
    fx = torch.clamp(bump1 + bump2 + 0.01*torch.sin(20*x), max=1.0)
    return fx.reshape(-1, 1)


bump1 = Problem(
    name="Bump1",
    evaluate=lambda x: Bump(x, loc1=-0.5, width1=0.1, loc2=0.5, width2=0.1, height2=0.8),
    cont_idxs=[0],
    cont_bounds=[[-1, 1]],
    disc_idxs=[],
    disc_vals=[],
    optimal=None,
    flags = {"janet"}
)

bump2 = Problem(
    name="Bump2",
    evaluate=lambda x: Bump(x, loc1=-0.1, width1=0.1, loc2=0.1, width2=0.1, height2=0.8),
    cont_idxs=[0],
    cont_bounds=[[-1, 1]],
    disc_idxs=[],
    disc_vals=[],
    optimal=None,
    flags = {"janet"}
)

bump3 = Problem(
    name="Bump3",
    evaluate=lambda x: Bump(x, loc1=-0.5, width1=0.1, loc2=0.5, width2=0.1, height2=0.3),
    cont_idxs=[0],
    cont_bounds=[[-1, 1]],
    disc_idxs=[],
    disc_vals=[],
    optimal=None,
    flags = {"janet"}
)

bump4 = Problem(
    name="Bump4",
    evaluate=lambda x: Bump(x, loc1=-0.5, width1=0.02, loc2=0.5, width2=0.1, height2=0.8),
    cont_idxs=[0],
    cont_bounds=[[-1, 1]],
    disc_idxs=[],
    disc_vals=[],
    optimal=None,
    flags = {"janet"}
)

sine1 = Problem(
    name="Sine1",
    evaluate=lambda x: torch.sin(2*torch.pi*x),
    cont_idxs=[0],
    cont_bounds=[[0, 1]],
    disc_idxs=[],
    disc_vals=[],
    optimal=1.0,
    flags = {"janet"}
)

sine5 = Problem(
    name="Sine5",
    evaluate=lambda x: torch.sin(2*torch.pi*5*x),
    cont_idxs=[0],
    cont_bounds=[[0, 1]],
    disc_idxs=[],
    disc_vals=[],
    optimal=1.0,
    flags = {"janet"}
)

from botorch.test_functions import Ackley
dtype = torch.float32

def Ackley2D(individuals): 
    
    assert torch.is_tensor(individuals) and individuals.size(1) == 2, "Input must be an n-by-2 PyTorch tensor."
    
    #############################################################################
    #############################################################################
    # Set function here:
    dimm = 2
    fun = Ackley(dim=dimm, negate=True).to(dtype=dtype, device=individuals.device)
    fun.bounds[0, :].fill_(-5)
    fun.bounds[1, :].fill_(10)
    dim = fun.dim
    lb, ub = fun.bounds
    #############################################################################
    #############################################################################
    
    
    n = individuals.size(0)

    fx = fun(individuals)
    fx = fx.reshape((n, 1))

    #############################################################################
    ## Constraints
    gx1 = torch.sum(individuals,1)  # sigma(x) <= 0 
    gx1 = gx1.reshape((n, 1))

    gx2 = torch.norm(individuals, p=2, dim=1)-5  # norm_2(x) -3 <= 0
    gx2 = gx2.reshape((n, 1))

    gx = torch.cat((gx1, gx2), 1)
    #############################################################################
    
    
    return gx, fx

def Ackley2D_Scaling(X):

    assert torch.is_tensor(X) and X.size(1) == 2, "Input must be an n-by-2 PyTorch tensor."
    
    X_scaled = X*15-5
    
    return X_scaled

ackley = Problem(
    name = "Ackley2D",
    evaluate = lambda x: Ackley2D(x.cpu())[1].to(x.device),
    cont_idxs = [0, 1],
    cont_bounds = [[-5, 10], [-5, 10]],
    disc_idxs = [],
    disc_vals = [],
    constraints = lambda x: Ackley2D(x.cpu())[0].to(x.device),
)


problems_list = [
    branin, goldstein, hartmann, 
    gear_train, styblinskitang,
    euler, shekel,
    # ackley, weldedbeam, pressurevessel, reinforcedconcretebeam,  # constrained
    cocabo_ackley5_mixed, cocabo_rosenbrock5_mixed,
    # jumpdiscontinuity, 
    *bbob_5dim_problems[0:75:15], 
    *bbob_10dim_problems[75:105:15], # pick 5 random problems
    # *bbob_10dim_problems[75:165:15], # pick 5 random problems
    # *bbob_10dim_problems[0:75:15], # pick 5 random problems
    # truss10D, truss25D,
    # bump1, bump2, bump3, bump4,
    # sine1, sine5
]

def get_problems_with_condition(flags=None, dim_range=None, problems_list=problems_list):
    if flags:
        problems = [problem for problem in problems_list if problem.flags.intersection(flags)]
    if dim_range:
        min_dim, max_dim = dim_range
        min_dim = min_dim or 0
        max_dim = max_dim or float('inf')
        problems = [problem for problem in problems_list if problem.dim >= min_dim and problem.dim <= max_dim]
    return problems


# # Check if all problems are valid and optimal
# for problem in problems_list:
#     problem.verify()