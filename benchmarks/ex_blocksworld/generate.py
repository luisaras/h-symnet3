import os
import re
import sys
import random

rng = random.Random()

PARAMS = "n_blocks horizon"

# ---------------------------------------------------------------------------
# Domains.
#
# Both versions have EXACTLY the same state fluents / predicates and the same
# action names:
#   on(b1,b2)  on-table(b)  clear(b)  holding(b)  emptyhand
#   detonated-on-table(b)         b detonated when put down (table destroyed)
#   detonated-on-block(b1,b2)     b1 detonated when placed on b2 (b2 destroyed)
#
# Relative to the original benchmark, the predicates no-detonated,
# no-destroyed and no-destroyed-table are replaced by the two fluents above so
# that every random explosion updates exactly one fluent. They are recovered as
#   no-detonated(x)    = not detonated-on-table(x)
#                        and not exists y. detonated-on-block(x, y)
#   no-destroyed(x)    = not exists y. detonated-on-block(y, x)
#   no-destroyed-table = not exists y. detonated-on-table(y)
# The refinement is exact: optimal values / plans are unchanged.
# ---------------------------------------------------------------------------

# How action preconditions are expressed in the RDDL:
#   "constraints": a state-action-constraints block. Planners such as PROST then
#                  only branch on applicable actions and the CPFs stay tiny
#                  (fast). Recommended.
#   "cpf":         no constraint block; an action whose PPDDL precondition does
#                  not hold is turned into a no-op inside every CPF. Works with
#                  parsers that have no constraints support, but the formulas
#                  are huge (PROST tasks of ~10 MB already with 3 blocks) and
#                  inapplicable actions stay in the branching factor.
# Single-action-per-step is enforced by max-nondef-actions = 1 in the instance.
PRECONDITION_MODE = "constraints"

# @NAME(args)@ tokens in RDDL_TEMPLATE are macros, expanded by expand_macros().
MACROS = {
    # block x has not been destroyed (nothing detonated while placed on it)
    "NODESTR": lambda x: "~(exists_{?y : block} [ detonated-on-block(?y, %s) ])" % x,
    # the table has not been destroyed
    "TABLEOK": lambda: "~(exists_{?y : block} [ detonated-on-table(?y) ])",
    # block x has not detonated
    "NDET": lambda x: "(~detonated-on-table(%s) ^ ~(exists_{?y : block} [ detonated-on-block(%s, ?y) ]))" % (x, x),
}

CONSTRAINTS_BLOCK = """
    state-action-constraints {

        forall_{?b1 : block, ?b2 : block} [
            pick-up(?b1, ?b2) => ( emptyhand ^ clear(?b1) ^ on(?b1, ?b2) ^ @NODESTR(?b1)@ )
        ];

        forall_{?b : block} [
            pick-up-from-table(?b) => ( emptyhand ^ clear(?b) ^ on-table(?b) ^ @NODESTR(?b)@ )
        ];

        forall_{?b : block} [
            put-down(?b) => ( holding(?b) ^ @TABLEOK()@ )
        ];

        forall_{?b1 : block, ?b2 : block} [
            put-on-block(?b1, ?b2) => ( holding(?b1) ^ clear(?b2) ^ @NODESTR(?b2)@ ^ (?b1 ~= ?b2) )
        ];
    };
"""

if PRECONDITION_MODE == "constraints":
    # actions are only ever executed when applicable: CPFs use the bare action fluents
    MACROS.update({
        "PU": lambda a, b: "pick-up(%s, %s)" % (a, b),
        "PT": lambda b: "pick-up-from-table(%s)" % b,
        "PD": lambda b: "put-down(%s)" % b,
        "PO": lambda a, b: "put-on-block(%s, %s)" % (a, b),
        "CONSTRAINTS": lambda: CONSTRAINTS_BLOCK,
    })
elif PRECONDITION_MODE == "cpf":
    # *applicable* versions of each action (action chosen AND precondition holds)
    MACROS.update({
        "PU": lambda a, b: "(pick-up(%s, %s) ^ emptyhand ^ clear(%s) ^ on(%s, %s) ^ @NODESTR(%s)@)" % (a, b, a, a, b, a),
        "PT": lambda b: "(pick-up-from-table(%s) ^ emptyhand ^ clear(%s) ^ on-table(%s) ^ @NODESTR(%s)@)" % (b, b, b, b),
        "PD": lambda b: "(put-down(%s) ^ holding(%s) ^ @TABLEOK()@)" % (b, b),
        "PO": lambda a, b: "(put-on-block(%s, %s) ^ holding(%s) ^ clear(%s) ^ @NODESTR(%s)@ ^ (%s ~= %s))" % (a, b, a, b, b, a, b),
        "CONSTRAINTS": lambda: "",
    })
else:
    raise ValueError("PRECONDITION_MODE must be 'constraints' or 'cpf'")


def expand_macros(text):
    pat = re.compile(r"@(\w+)\(([^()]*)\)@")
    while True:
        m = pat.search(text)
        if not m:
            return text
        args = [a.strip() for a in m.group(2).split(",") if a.strip()]
        text = text[:m.start()] + MACROS[m.group(1)](*args) + text[m.end():]


RDDL_TEMPLATE = """\
domain ex_blocksworld_mdp {

    requirements = {
        reward-deterministic
    };

    types {
        block : object;
    };

    pvariables {

        // goal configuration (set in the non-fluents block of the instance)
        GOAL-ON(block, block) : { non-fluent, bool, default = false };

        // actions (instance sets max-nondef-actions = 1)
        pick-up(block, block)      : { action-fluent, bool, default = false };
        pick-up-from-table(block)  : { action-fluent, bool, default = false };
        put-down(block)            : { action-fluent, bool, default = false };
        put-on-block(block, block) : { action-fluent, bool, default = false };

        // state
        on(block, block)     : { state-fluent, bool, default = false };
        on-table(block)      : { state-fluent, bool, default = false };
        clear(block)         : { state-fluent, bool, default = false };
        holding(block)       : { state-fluent, bool, default = false };
        emptyhand            : { state-fluent, bool, default = true  };

        // block ?b detonated when put down on the table (this destroyed the table)
        detonated-on-table(block)        : { state-fluent, bool, default = false };
        // block ?b1 detonated when placed on ?b2 (this destroyed ?b2)
        detonated-on-block(block, block) : { state-fluent, bool, default = false };
    };

    cpfs {

        on'(?b1, ?b2) =
            if ( @PO(?b1, ?b2)@ )
            then true
            else if ( @PU(?b1, ?b2)@ )
                 then false
                 else on(?b1, ?b2);

        on-table'(?b) =
            if ( @PD(?b)@ )
            then true
            else if ( @PT(?b)@ )
                 then false
                 else on-table(?b);

        clear'(?b) =
            if ( exists_{?b1 : block} [ @PU(?b1, ?b)@ ] )
            then true
            else if ( exists_{?b1 : block} [ @PO(?b1, ?b)@ ] )
                 then false
                 else clear(?b);

        holding'(?b) =
            if ( (exists_{?b2 : block} [ @PU(?b, ?b2)@ ]) | @PT(?b)@ )
            then true
            else if ( @PD(?b)@ | (exists_{?b2 : block} [ @PO(?b, ?b2)@ ]) )
                 then false
                 else holding(?b);

        emptyhand' =
            if ( (exists_{?b1 : block, ?b2 : block} [ @PU(?b1, ?b2)@ ])
                 | (exists_{?b : block} [ @PT(?b)@ ]) )
            then false
            else if ( (exists_{?b : block} [ @PD(?b)@ ])
                      | (exists_{?b1 : block, ?b2 : block} [ @PO(?b1, ?b2)@ ]) )
                 then true
                 else emptyhand;

        // put-down: w.p. 2/5, if ?b has not detonated yet, it detonates
        // (and thereby destroys the table). Once true, stays true.
        detonated-on-table'(?b) =
            if ( detonated-on-table(?b) )
            then true
            else if ( @PD(?b)@ ^ @NDET(?b)@ )
                 then Bernoulli(0.4)
                 else false;

        // put-on-block: w.p. 1/10, if ?b1 has not detonated yet, it detonates
        // (and thereby destroys ?b2). Once true, stays true.
        detonated-on-block'(?b1, ?b2) =
            if ( detonated-on-block(?b1, ?b2) )
            then true
            else if ( @PO(?b1, ?b2)@ ^ @NDET(?b1)@ )
                 then Bernoulli(0.1)
                 else false;
    };

    reward = sum_{?b1 : block, ?b2 : block} [ GOAL-ON(?b1, ?b2) ^ on(?b1, ?b2) ];
@CONSTRAINTS()@
}
"""

RDDL_DOMAIN = expand_macros(RDDL_TEMPLATE)

PPDDL_DOMAIN = """\
(define (domain exploding-blocksworld)
  (:requirements :typing :conditional-effects :probabilistic-effects :equality
                 :negative-preconditions :universal-preconditions)
  (:types block)
  (:predicates (on ?b1 ?b2 - block) (on-table ?b - block) (clear ?b - block) (holding ?b - block) (emptyhand)
               (detonated-on-table ?b - block) (detonated-on-block ?b1 ?b2 - block))

  (:action pick-up
   :parameters (?b1 ?b2 - block)
   :precondition (and (emptyhand) (clear ?b1) (on ?b1 ?b2)
                      (forall (?y - block) (not (detonated-on-block ?y ?b1))))
   :effect (and (holding ?b1) (clear ?b2) (not (emptyhand)) (not (on ?b1 ?b2)))
  )
  (:action pick-up-from-table
   :parameters (?b - block)
   :precondition (and (emptyhand) (clear ?b) (on-table ?b)
                      (forall (?y - block) (not (detonated-on-block ?y ?b))))
   :effect (and (holding ?b) (not (emptyhand)) (not (on-table ?b)))
  )
  (:action put-down
   :parameters (?b - block)
   :precondition (and (holding ?b)
                      (forall (?y - block) (not (detonated-on-table ?y))))
   :effect (and (emptyhand) (on-table ?b) (not (holding ?b))
                (probabilistic 2/5
                  (when (and (not (detonated-on-table ?b))
                             (forall (?y - block) (not (detonated-on-block ?b ?y))))
                        (detonated-on-table ?b))))
  )
  (:action put-on-block
   :parameters (?b1 ?b2 - block)
   :precondition (and (holding ?b1) (clear ?b2)
                      (forall (?y - block) (not (detonated-on-block ?y ?b2)))
                      (not (= ?b1 ?b2)))
   :effect (and (emptyhand) (on ?b1 ?b2) (not (holding ?b1)) (not (clear ?b2))
                (probabilistic 1/10
                  (when (and (not (detonated-on-table ?b1))
                             (forall (?y - block) (not (detonated-on-block ?b1 ?y))))
                        (detonated-on-block ?b1 ?b2))))
  )
)

;; Original authors: Michael Littman and David Weissman
;; Modified by: Blai Bonet, Sam Toyer
;; Explosion bookkeeping refined into detonated-on-table / detonated-on-block
;; (equivalent to the original no-detonated / no-destroyed / no-destroyed-table).
"""


# ---------------------------------------------------------------------------
# Random problem generation
# ---------------------------------------------------------------------------

def random_towers(blocks):
    """Randomly partition the blocks into towers (each list is bottom -> top)."""
    blocks = list(blocks)
    rng.shuffle(blocks)
    towers, current = [], [blocks[0]]
    for b in blocks[1:]:
        if rng.random() < 0.5:
            current.append(b)
        else:
            towers.append(current)
            current = [b]
    towers.append(current)
    return towers


def tower_relations(towers):
    """Return the list of (top, bottom) `on` pairs for a set of towers."""
    return [(t[i + 1], t[i]) for t in towers for i in range(len(t) - 1)]


def sanitize(name):
    """Make a name a valid identifier in both languages."""
    name = re.sub(r"[^A-Za-z0-9_\-]", "-", name)
    return name if re.match(r"[A-Za-z]", name) else "i-" + name


def build_instances(instance_name, n_blocks, horizon):
    n_blocks, horizon = int(n_blocks), int(horizon)
    if n_blocks < 2:
        raise ValueError("n_blocks must be >= 2")
    if horizon < 1:
        raise ValueError("horizon must be >= 1")
    name = sanitize(instance_name)

    blocks = ["b%d" % (i + 1) for i in range(n_blocks)]

    # Initial state, and a goal that is non-trivial and not already satisfied.
    init_towers = random_towers(blocks)
    init_on = set(tower_relations(init_towers))
    while True:
        goal_on = tower_relations(random_towers(blocks))
        if goal_on and not set(goal_on) <= init_on:
            break

    # ---- shared fact lists, so both languages describe the same problem ----
    init_on_table = [t[0] for t in init_towers]
    init_clear = [t[-1] for t in init_towers]
    init_on_pairs = tower_relations(init_towers)
    # emptyhand is true initially; all detonated-* fluents are false initially

    # ---- RDDL ----
    rddl_init = [("on-table(%s);" % b) for b in init_on_table]
    rddl_init += [("on(%s, %s);" % p) for p in init_on_pairs]
    rddl_init += [("clear(%s);" % b) for b in init_clear]
    # emptyhand defaults to true; detonated-* default to false

    rddl_instance = (
        "\n"
        "non-fluents %s-nf {\n"
        "    domain = ex_blocksworld_mdp;\n"
        "    objects {\n"
        "        block : {%s};\n"
        "    };\n"
        "    non-fluents {\n"
        "%s\n"
        "    };\n"
        "}\n"
        "\n"
        "instance %s {\n"
        "    domain = ex_blocksworld_mdp;\n"
        "    non-fluents = %s-nf;\n"
        "    init-state {\n"
        "%s\n"
        "    };\n"
        "    max-nondef-actions = 1;\n"
        "    horizon = %d;\n"
        "    discount = 1.0;\n"
        "}\n"
    ) % (
        name,
        ", ".join(blocks),
        "\n".join("        GOAL-ON(%s, %s);" % p for p in goal_on),
        name,
        name,
        "\n".join("        " + s for s in rddl_init),
        horizon,
    )

    # ---- PPDDL ----
    ppddl_init = ["(emptyhand)"]
    ppddl_init += ["(on-table %s)" % b for b in init_on_table]
    ppddl_init += ["(on %s %s)" % p for p in init_on_pairs]
    ppddl_init += ["(clear %s)" % b for b in init_clear]

    ppddl_problem = (
        "(define (problem %s)\n"
        "  (:domain exploding-blocksworld)\n"
        "  (:objects %s - block)\n"
        "  (:init\n%s)\n"
        "  (:goal (and\n%s))\n"
        ")\n"
        ";; Equivalent RDDL instance uses horizon = %d\n"
    ) % (
        name,
        " ".join(blocks),
        "\n".join("    " + s for s in ppddl_init) + "\n  ",
        "\n".join("    (on %s %s)" % p for p in goal_on) + "\n  ",
        horizon,
    )

    return rddl_instance, PPDDL_DOMAIN, ppddl_problem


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


def validate_args(*args):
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
    create_instances(*args)