from pandas_tasks import analyze_titanic, TitanicInput
from correlation_tasks import analyze_brain_correlations, BrainDataInput

print("=== TITANIC ===")
print(analyze_titanic(TitanicInput(csv_path="titanic.csv")))

print()
print("=== BRAIN ===")
print(analyze_brain_correlations(BrainDataInput(csv_path="brainsize.txt")))