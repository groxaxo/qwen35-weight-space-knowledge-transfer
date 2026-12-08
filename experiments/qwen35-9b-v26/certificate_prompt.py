"""The frozen 9B certificate prompt from the original hard V25 comparison."""
STEP_INSTRUCTIONS = {
    "scheduling": "The Steps JSON object maps each job to its earliest finish minute.",
    "transfers": "The Steps JSON array lists the amounts actually moved, in transfer order.",
    "fractions": "The Steps JSON array lists the running sums before the final multiplication.",
    "linear_system": "The Steps JSON array is [x, y].",
}
FORMAT = (" Finish with two lines. Write `Steps: ` followed by the specified JSON. "
          "Write `Final answer: ` followed by one exact number. Use quoted exact numeric strings "
          "for the JSON values, such as \"3/7\". A short derivation is optional.")

def prompt_for(row):
    return row["prompt"] + "\n\n" + STEP_INSTRUCTIONS[row["family"]] + FORMAT
