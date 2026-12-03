import fileinput
Line = []
for line in fileinput.input(files='winequality-white.csv'):
    for char in line:
        if char == ";":
            char = ","
        Line.append(char)

new_file = open("winequality-white-csv.csv", "w")
for char in Line:
    new_file.write(char)
new_file.close()