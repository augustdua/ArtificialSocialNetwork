import itertools

def compute_banzhaf_indices(participating_countries, voting_weights, quorum):
    """
    Computes the Absolute and Relative Banzhaf Power Indices for a list of
    participating countries with given voting weights and a quorum.

    Args:
        participating_countries (list): A list of country identifiers (strings).
        voting_weights (dict): A dictionary mapping country identifiers to their
                               integer voting weights.
        quorum (int): The minimum total weight required for a coalition to be winning.

    Returns:
        tuple: A tuple containing two dictionaries:
            - critical_counts (dict): Absolute Banzhaf Indices (number of times
                                      each country is critical).
            - relative_banzhaf_indices (dict): Relative Banzhaf Indices.
    """
    critical_counts = {country: 0 for country in participating_countries}

    for current_country in participating_countries:
        # Create a list of all other participating countries
        other_countries = [c for c in participating_countries if c != current_country]

        # Iterate through all possible sizes of sub-coalitions from other_countries
        for r in range(len(other_countries) + 1):
            # Generate all sub-coalitions of size 'r' from other_countries
            for sub_coalition_tuple in itertools.combinations(other_countries, r):
                sub_coalition = list(sub_coalition_tuple)

                # Calculate the total voting weight of this sub_coalition
                weight_of_sub_coalition = sum(voting_weights[member_country] for member_country in sub_coalition)

                # Calculate the total voting weight if current_country joins this sub_coalition
                weight_with_current_country = weight_of_sub_coalition + voting_weights[current_country]

                # Check if current_country is critical:
                # The sub_coalition is losing WITHOUT current_country,
                # AND the coalition (sub_coalition + current_country) is winning WITH current_country.
                if weight_of_sub_coalition < quorum and weight_with_current_country >= quorum:
                    critical_counts[current_country] += 1
    
    # Calculate the total sum of all critical counts
    total_critical_counts = sum(critical_counts.values())

    # Calculate Relative Banzhaf Indices
    relative_banzhaf_indices = {}
    if total_critical_counts > 0:
        for country, count in critical_counts.items():
            relative_banzhaf_indices[country] = count / total_critical_counts
    else:
        # If no country is ever critical, their relative power is 0.
        # (Or 1/N if an alternative interpretation for this edge case is desired)
        for country in participating_countries:
            relative_banzhaf_indices[country] = 0.0
            
    return critical_counts, relative_banzhaf_indices

# --- Example Usage based on the data in image_024865.png ---

# Data for the period 1958-72
countries_1958_72 = ["F", "D", "I", "B", "NL", "L"]
weights_1958_72 = {"F": 4, "D": 4, "I": 4, "B": 2, "NL": 2, "L": 1}
quorum_1958_72 = 12

print("Period: 1958-72")
print(f"Participating Countries: {countries_1958_72}")
print(f"Voting Weights: {weights_1958_72}")
print(f"Quorum: {quorum_1958_72}")

abs_indices_58_72, rel_indices_58_72 = compute_banzhaf_indices(
    countries_1958_72, weights_1958_72, quorum_1958_72
)

print("Absolute Banzhaf Indices (Critical Counts):")
for country, count in abs_indices_58_72.items():
    print(f"  {country}: {count}")

print("Relative Banzhaf Indices:")
for country, index in rel_indices_58_72.items():
    print(f"  {country}: {index:.4f}")
print("-" * 40)

# Data for the period 1973-80
countries_1973_80 = ["F", "D", "I", "GB", "B", "NL", "DK", "IRL", "L"]
weights_1973_80 = {
    "F": 10, "D": 10, "I": 10, "GB": 10, 
    "B": 5, "NL": 5, 
    "DK": 3, "IRL": 3, 
    "L": 2
}
quorum_1973_80 = 41

print("\nPeriod: 1973-80")
print(f"Participating Countries: {countries_1973_80}")
print(f"Voting Weights: {weights_1973_80}")
print(f"Quorum: {quorum_1973_80}")

abs_indices_73_80, rel_indices_73_80 = compute_banzhaf_indices(
    countries_1973_80, weights_1973_80, quorum_1973_80
)

print("Absolute Banzhaf Indices (Critical Counts):")
for country, count in abs_indices_73_80.items():
    print(f"  {country}: {count}")

print("Relative Banzhaf Indices:")
for country, index in rel_indices_73_80.items():
    print(f"  {country}: {index:.4f}")
print("-" * 40)