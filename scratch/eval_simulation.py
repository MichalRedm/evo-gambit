import random
import numpy as np
import matplotlib.pyplot as plt


class Individual:
    def __init__(self, id, true_power, elo=1000):
        self.id = id
        self.true_power = true_power
        self.elo = elo
        self.games_played = 0

    def __repr__(self):
        return f"Ind(id={self.id}, p={self.true_power:.1f}, elo={self.elo:.1f})"


class MockGame:
    @staticmethod
    def play(p1_power, p2_power):
        # ELO-style probability
        prob = 1 / (1 + 10 ** ((p2_power - p1_power) / 400))
        if random.random() < prob:
            return 1.0  # P1 wins
        elif random.random() < 0.1:  # Small chance of draw
            return 0.5
        else:
            return 0.0  # P2 wins


class EloSystem:
    def __init__(self, k_factor=32):
        self.k_factor = k_factor

    def get_expected_score(self, r_a, r_b):
        return 1 / (1 + 10 ** ((r_b - r_a) / 400))

    def update(self, ind_a, ind_b, score_a, update_b=True):
        e_a = self.get_expected_score(ind_a.elo, ind_b.elo)

        ind_a.elo += self.k_factor * (score_a - e_a)
        if update_b:
            ind_b.elo += self.k_factor * ((1 - score_a) - (1 - e_a))

        ind_a.games_played += 1
        ind_b.games_played += 1


def run_simulation(generations=50, pop_size=20, games_per_ind=10):
    # Anchor: fixed reference
    anchor = Individual("anchor", true_power=1000, elo=1000)

    # Initial population
    population = [
        Individual(f"gen0_{i}", true_power=1000 + random.normalvariate(0, 50))
        for i in range(pop_size)
    ]
    hof = []

    elo_sys = EloSystem()

    history = {
        "avg_true_power": [],
        "avg_elo": [],
        "best_true_power": [],
        "best_elo": [],
        "correlation": [],
    }

    for gen in range(generations):
        # 1. Evaluation
        # Each individual plays games
        for ind in population:
            for _ in range(games_per_ind):
                # Choose opponent
                r = random.random()
                if r < 0.4:  # 40% population
                    opp = random.choice(population)
                    if opp == ind:
                        continue
                    elo_sys.update(
                        ind, opp, MockGame.play(ind.true_power, opp.true_power)
                    )
                elif r < 0.8 and hof:  # 40% HoF
                    opp = random.choice(hof)
                    # We update both, but HoF is frozen code-wise, its ELO still evolves to reflect reality
                    elo_sys.update(
                        ind, opp, MockGame.play(ind.true_power, opp.true_power)
                    )
                else:  # 20% Anchor
                    # Anchor ELO is FIXED at 1000
                    elo_sys.update(
                        ind,
                        anchor,
                        MockGame.play(ind.true_power, anchor.true_power),
                        update_b=False,
                    )
                    anchor.elo = 1000  # Force reset just in case

        # Record stats
        true_powers = [ind.true_power for ind in population]
        elos = [ind.elo for ind in population]

        history["avg_true_power"].append(np.mean(true_powers))
        history["avg_elo"].append(np.mean(elos))
        history["best_true_power"].append(np.max(true_powers))
        history["best_elo"].append(np.max(elos))

        if len(set(true_powers)) > 1 and len(set(elos)) > 1:
            corr = np.corrcoef(true_powers, elos)[0, 1]
            history["correlation"].append(corr)
        else:
            history["correlation"].append(0)

        # 2. Selection
        # Tournament selection
        def select():
            participants = random.sample(population, 3)
            return max(participants, key=lambda x: x.elo)

        # 3. Reproduction
        new_population = []
        # Elitism
        best_ind = max(population, key=lambda x: x.elo)
        new_population.append(
            Individual(f"gen{gen + 1}_elite", best_ind.true_power, best_ind.elo)
        )

        while len(new_population) < pop_size:
            parent = select()
            # Mutation: slight improvement on average
            child_power = parent.true_power + random.normalvariate(5, 10)
            # Inherit ELO? Maybe with some penalty or just start fresh?
            # Start fresh at 1000 is safer but slower to converge.
            # Start at parent ELO might bias towards older lines.
            # Let's start at average of population ELO.
            child_elo = np.mean([ind.elo for ind in population])
            new_population.append(
                Individual(
                    f"gen{gen + 1}_{len(new_population)}", child_power, child_elo
                )
            )

        # Add to HoF
        hof.append(Individual(f"hof_{gen}", best_ind.true_power, best_ind.elo))
        if len(hof) > 20:  # Keep latest 20
            hof.pop(0)

        population = new_population

    return history


def plot_results(history):
    fig, axs = plt.subplots(2, 2, figsize=(15, 10))

    axs[0, 0].plot(history["avg_true_power"], label="Avg True Power")
    axs[0, 0].plot(history["best_true_power"], label="Best True Power")
    axs[0, 0].set_title("True Power Progress")
    axs[0, 0].legend()

    axs[0, 1].plot(history["avg_elo"], label="Avg Elo")
    axs[0, 1].plot(history["best_elo"], label="Best Elo")
    axs[0, 1].set_title("Elo Progress")
    axs[0, 1].legend()

    axs[1, 0].plot(history["correlation"], label="Power-Elo Correlation")
    axs[1, 0].set_title("Correlation")
    axs[1, 0].set_ylim(0, 1)

    plt.tight_layout()
    plt.savefig("scratch/simulation_results.png")
    print("Simulation results saved to scratch/simulation_results.png")


if __name__ == "__main__":
    history = run_simulation()
    plot_results(history)

    print("\nSimulation Summary:")
    print(
        f"{'Gen':>3} | {'Avg True Power':>15} | {'Avg Elo':>10} | {'Correlation':>12}"
    )
    print("-" * 50)
    for i in [0, 9, 19, 29, 39, 49]:
        if i < len(history["avg_true_power"]):
            print(
                f"{i:>3} | {history['avg_true_power'][i]:>15.2f} | {history['avg_elo'][i]:>10.2f} | {history['correlation'][i]:>12.4f}"
            )
