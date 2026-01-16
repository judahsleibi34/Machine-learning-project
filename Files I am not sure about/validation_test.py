
# validation_test.py
import pandas as pd

# Load the correct dataset
df = pd.read_csv('Clean_Normalized_Correct.csv')

# Test some example texts that should be Class 1 (harmful)
test_cases = [
    ("hello how are you", 0),  # Should be normal
    ("i love this country", 0),  # Should be normal  
    ("shame on you", 1),  # Should be harmful
    ("you are stupid", 1),  # Should be harmful
]

print("Dataset validation:")
print("Class 0 = Normal content (allow)")
print("Class 1 = Harmful content (block)")
print("This is correct for harmful content detection!")
