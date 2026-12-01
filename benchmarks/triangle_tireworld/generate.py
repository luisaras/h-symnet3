import os
import re
import sys
import random

rng = random.Random()

PARAMS = "n_locations prob horizon"

# Rewards (kept equal to the RDDL domain: +100 for reaching the goal, -1 per step)
GOAL_REWARD = 100
STEP_COST = 1

# ---------------------------------------------------------------------------
# Topology
# ---------------------------------------------------------------------------
# The map is a triangle with `k` rows; row r (1..k) has r locations, named
# l-<r>-<c> with 1 <= c <= r. So n_locations = k (k + 1) / 2.
#
#            l-1-1                       <- apex
#          l-2-1 l-2-2
#        l-3-1 l-3-2 l-3-3
#      l-4-1 l-4-2 l-4-3 l-4-4           <- start = l-k-1, goal = l-k-k
#
# Roads (bidirectional):
#   * the two diagonals  (r,c)-(r+1,c) and (r,c)-(r+1,c+1)
#   * horizontal roads inside rows 1..k-1 (no horizontal road in the last row)
#
# Consequently, the shortest start->goal route climbs one row, crosses it
# horizontally and comes back down (length k), but none of those locations has
# a spare tire. The only fully "safe" route follows the two outer edges through
# the apex (length 2(k-1)); every location on it holds a spare tire, so it can
# always be completed. This is the "probabilistically interesting" structure
# of the triangle tireworld.

def triangle_side(n_locations):
    """Return k such that k(k+1)/2 == n_locations, or None."""
    k = int(round(((8 * n_locations + 1) ** 0.5 - 1) / 2))
    return k if k * (k + 1) // 2 == n_locations else None


def loc(r, c):
    return "l-%d-%d" % (r, c)


def build_topology(k):
    locations = [loc(r, c) for r in range(1, k + 1) for c in range(1, r + 1)]
    roads = set()

    def add(a, b):
        roads.add((a, b))
        roads.add((b, a))

    for r in range(1, k):
        for c in range(1, r + 1):
            add(loc(r, c), loc(r + 1, c))
            add(loc(r, c), loc(r + 1, c + 1))
    for r in range(1, k):  # horizontals, except in the last row
        for c in range(1, r):
            add(loc(r, c), loc(r, c + 1))

    start = loc(k, 1)
    goal = loc(k, k)
    # Spare tires on every location of the safe path (both outer edges),
    # except the goal where one is not needed.
    spares = [loc(r, 1) for r in range(1, k + 1)] + \
             [loc(r, r) for r in range(2, k)]
    return locations, sorted(roads), start, goal, spares


def fmt(x):
    return ("%.10f" % x).rstrip("0").rstrip(".") if x != int(x) else str(int(x))


# ---------------------------------------------------------------------------
# Instance builders
# ---------------------------------------------------------------------------

def build_rddl(instance_name, locations, roads, start, goal, spares, prob, horizon):
    nf = "nf_" + instance_name
    lines = []
    lines.append("non-fluents %s {" % nf)
    lines.append("  domain = triangle_tireworld_mdp;")
    lines.append("  objects {")
    lines.append("    location : {%s};" % ", ".join(locations))
    lines.append("  };")
    lines.append("  non-fluents {")
    # The domain uses Bernoulli(FLAT-PROB) for the *new value of not-flattire*,
    # so FLAT-PROB is the probability of NOT getting a flat tire on a move.
    lines.append("    FLAT-PROB = %s;" % fmt(1.0 - prob))
    for a, b in roads:
        lines.append("    road(%s,%s);" % (a, b))
    lines.append("    goal-location(%s);" % goal)
    lines.append("  };")
    lines.append("}")
    lines.append("")
    lines.append("instance %s {" % instance_name)
    lines.append("  domain = triangle_tireworld_mdp;")
    lines.append("  non-fluents = %s;" % nf)
    lines.append("  init-state {")
    lines.append("    vehicle-at(%s);" % start)
    lines.append("    not-flattire;")
    for s in spares:
        lines.append("    spare-in(%s);" % s)
    lines.append("  };")
    lines.append("  max-nondef-actions = 1;")
    lines.append("  horizon = %d;" % horizon)
    lines.append("  discount = 1.0;")
    lines.append("}")
    return "\n".join(lines) + "\n"


def build_ppddl_domain(instance_name, prob):
    return """\
(define (domain triangle-tire)
  (:requirements :typing :strips :equality :probabilistic-effects :rewards)
  (:types location)
  (:predicates (vehicle-at ?loc - location)
               (spare-in ?loc - location)
               (road ?from - location ?to - location)
               (not-flattire) (hasspare))
  (:functions (reward))
  (:action move-car
    :parameters (?from - location ?to - location)
    :precondition (and (vehicle-at ?from) (road ?from ?to) (not-flattire))
    :effect (and (vehicle-at ?to) (not (vehicle-at ?from))
                 (decrease (reward) %(step)d)
                 (probabilistic %(prob)s (not (not-flattire)))))
  (:action loadtire
    :parameters (?loc - location)
    :precondition (and (vehicle-at ?loc) (spare-in ?loc))
    :effect (and (hasspare) (not (spare-in ?loc))
                 (decrease (reward) %(step)d)))
  (:action changetire
    :precondition (hasspare)
    :effect (and (not (hasspare)) (not-flattire)
                 (decrease (reward) %(step)d)))
)
""" % {"prob": fmt(prob), "step": STEP_COST}


def build_ppddl_problem(instance_name, locations, roads, start, goal, spares):
    lines = []
    lines.append("(define (problem %s)" % instance_name)
    lines.append("  (:domain triangle-tire)")
    lines.append("  (:objects %s - location)" % " ".join(locations))
    lines.append("  (:init (vehicle-at %s)" % start)
    for a, b in roads:
        lines.append("         (road %s %s)" % (a, b))
    for s in spares:
        lines.append("         (spare-in %s)" % s)
    lines.append("         (not-flattire)")
    lines.append("         (= (reward) 0))")
    lines.append("  (:goal (vehicle-at %s))" % goal)
    lines.append("  (:goal-reward %d)" % GOAL_REWARD)
    lines.append("  (:metric maximize (reward)))")
    return "\n".join(lines) + "\n"


def build_instances(instance_name, n_locations, prob, horizon):
    n_locations, prob, horizon = int(n_locations), float(prob), int(horizon)
    k = triangle_side(n_locations)
    locations, roads, start, goal, spares = build_topology(k)

    rddl = build_rddl(instance_name, locations, roads, start, goal, spares, prob, horizon)
    ppddl_domain = build_ppddl_domain(instance_name, prob)
    ppddl_problem = build_ppddl_problem(instance_name, locations, roads, start, goal, spares)
    return rddl, ppddl_domain, ppddl_problem


def create_instances(rddl_dir, instance_name, *args):
    rddl, ppddl_domain, ppddl_problem = build_instances(instance_name, *args)
    # File names
    rddl_file = os.path.join(rddl_dir, instance_name + ".rddl")
    ppddl_dir = rddl_dir.replace("rddl", "ppddl")
    ppddl_file = os.path.join(ppddl_dir, instance_name + ".ppddl")
    # Write RDDL
    os.makedirs(rddl_dir, exist_ok=True)
    with open(rddl_file, "w") as f:
        f.write(rddl)
    print("Created file: " + rddl_file)
    # Write PPDDL
    os.makedirs(ppddl_dir, exist_ok=True)
    with open(ppddl_file, "w") as f:
        f.write(ppddl_domain + "\n")
        f.write(ppddl_problem)
    print("Created file: " + ppddl_file)


def validate_args(dataset: str, args):
    instance_name = args[1]
    n_locations = int(args[2])
    if triangle_side(n_locations) is None or n_locations < 3:
        valid = [k * (k + 1) // 2 for k in range(2, 20)]
        print("n_locations must be a triangular number k(k+1)/2 with k >= 2 "
                         "(%s, ...), got %s" % (", ".join(map(str, valid)), n_locations))
        return False
    return True


if __name__ == "__main__":
    params = PARAMS.split()
    n_args = len(params) + 2  # plus out_dir and instance_name
    args = sys.argv[1:]  # Remove filename
    if len(args) == n_args + 1:
        seed = args.pop(n_args)
        rng.seed(int(seed))
    if len(args) != n_args:
        print("Wrong number of args. Usage: out_dir instance_name " + PARAMS + " [seed]")
        sys.exit(-1)
    try:
        create_instances(*args)
    except ValueError as e:
        print("Invalid arguments: " + str(e))
        sys.exit(-1)