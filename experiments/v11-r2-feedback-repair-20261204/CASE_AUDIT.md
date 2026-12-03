# Per-task audit

All columns score the same 17 cases against all ten source assertions. P = pass, F = failure. Initial failure describes the saved V11 candidate.

| Function | Initial failure | Original | V5 no feedback | V5 feedback | V5 fresh | Teacher | Mapped | Native | Random | Shuffled |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| robot_movement | parse/policy | P | F | F | F | P | F | F | F | F |
| generate_random_word | runtime | F | F | F | F | P | F | F | F | F |
| match_brackets | parse/policy | F | F | F | F | P | F | F | F | F |
| generate_json_response | runtime | F | F | F | F | P | F | F | F | F |
| top_n_frequent_words | runtime | F | F | F | F | P | F | F | F | F |
| count_unique_characters | runtime | F | F | F | F | P | F | F | F | F |
| quicksort_descending | runtime | F | F | F | F | F | F | F | F | F |
| sum_of_odds | runtime | F | P | P | P | P | P | P | P | P |
| fetch_user_data | parse/policy | F | F | F | P | P | F | F | F | F |
| word_frequency | runtime | F | F | F | F | P | F | F | F | F |
| calculate_bonus | runtime | F | F | F | F | P | F | F | F | F |
| format_time | runtime | F | F | F | F | P | F | F | F | F |
| convert_to_tuple | runtime | F | F | F | P | P | F | F | F | F |
| find_longest_common_substring | parse/policy | F | F | F | F | P | F | F | F | F |
| longest_valid_parentheses | parse/policy | F | F | F | F | P | F | F | F | F |
| even_numbers | runtime | F | F | F | F | P | F | F | F | F |
| find_longest_palindromic_substring | parse/policy | F | F | F | P | P | F | F | F | F |

The resynthesis even_numbers failure is a confirmed memory-limit failure and remains in the denominator. Full prompts, generated code and execution receipts are in runs/.
