import fileinput
import numpy as np

W = np.array([])
i=0
test = []
w_row = []
w_entry=[]
t_entry=[]
t_row=[]
for line in fileinput.input(files='dataset/winequality-white-csv.csv'):
    entry = []
    #np.append(W, [])
    for char in line:
        test.append(char)
        if char != "," and char != "\n":
            entry.append(char)
        elif char == "\n":
            t_entry.append(''.join(entry))
            entry = []
        else:
            w_entry.append(''.join(entry))
            entry = []
    
    w_row.append(w_entry)
    t_row.append(t_entry)
    w_entry=[]
    t_entry=[]
    i+=1
#print(w_entry)
#print(w_row)
w_header = w_row[0]
t_header = t_row[0]
del w_row[0]
del t_row[0]

print("\n--> Split data into training and testing <--")
print("length of w_row:", len(w_row))
training_length = int(len(w_row) * 0.8)
testing_length = len(w_row) - training_length

testing_w = np.array(w_row[training_length-1 : ], dtype=float)
testing_t = np.array(t_row[training_length-1 : ], dtype=float)
print("test w matrix size:", testing_w.shape)
print("test t matrix size:", testing_t.shape)

W = np.array(w_row[0 : training_length-1], dtype=float)
T = np.array(t_row[0 : training_length-1], dtype=float)
print("training w matrix size:", W.shape)
print("training t matrix size:", T.shape)
#print(w_header)
#print(t_header)

print("\n--> Train model on training data <--")
print("no regularisation variable used")
Wt = W.T
inv_W_Wt = np.linalg.inv(np.dot(Wt, W))
#print(inv_W_Wt.shape)
Theta = np.dot(inv_W_Wt, np.dot(Wt, T))
print("hyperplane co-efficients:\n", Theta)
print("shape of Theta:", Theta.shape)

print("\n--> Test accuracy on testing data <--")
prediction = np.dot(testing_w, Theta)
error = testing_t - prediction
sqr_error = error ** 2
summed_sqr_errors = sqr_error.sum()
mean_sqr_errors = summed_sqr_errors/testing_length
print("summed square errors is:", summed_sqr_errors)
print("testing length:", testing_length)
print("average square errors:", mean_sqr_errors)
y_bar = testing_t.sum()/testing_t.shape[0]
ss_tot = ((testing_t - y_bar)**2).sum()

R_2 = 1 - mean_sqr_errors / ss_tot
print("R^2:", R_2)

print("\n--> For example <--")
print("The values of the last entry is:\n", testing_w[-1])
print("the rated value should be:",np.dot(testing_w[-1],Theta))
print("This tracks as the average error is:", mean_sqr_errors)
print("\nTake any other entry and the score is:", np.dot(testing_w[-2],Theta))