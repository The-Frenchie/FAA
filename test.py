import fileinput
import numpy as np
import scipy
import math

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

#   --- Split data into training and testing data ---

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

# add bias
W = np.hstack([np.ones((W.shape[0], 1)), W])
testing_w = np.hstack([np.ones((testing_w.shape[0], 1)), testing_w])

#    --- Train model on data ---
print("\n--> Train model on training data <--")
print("no regularisation variable used")
def train(W):
    Wt = W.T
    W_Wt = np.dot(Wt, W)
    inv_W_Wt = np.linalg.inv(W_Wt)
    #print(inv_W_Wt.shape)
    Theta = np.dot(inv_W_Wt, np.dot(Wt, T))
    return Theta

Theta = train(W)
print("hyperplane co-efficients:\n", Theta)
print("shape of Theta:", Theta.shape)

print("\n--> Test accuracy on testing data <--")
def accuracy(testing_w, testing_t, testing_length, Theta):
    prediction = np.dot(testing_w, Theta)
    error = testing_t - prediction
    sqr_error = error ** 2
    summed_sqr_errors = sqr_error.sum()
    mean_sqr_errors = summed_sqr_errors/testing_length
    rmse = math.sqrt(mean_sqr_errors)
    #print("summed square errors is:", summed_sqr_errors)
    #print("testing length:", testing_length)
    #print("average errors:", math.sqrt(mean_sqr_errors))
    y_bar = testing_t.sum()/testing_t.shape[0]
    ss_tot = ((testing_t - y_bar)**2).sum()

    R_2 = 1 - summed_sqr_errors / ss_tot
    return rmse, R_2

rmse, R_2 = accuracy(testing_w, testing_t, testing_length, Theta)
print("Root mean square error:", rmse)

print("\n--> For example <--")
print("The values of the last entry is:\n", testing_w[-1])
print("the rated value should be:",np.dot(testing_w[-1],Theta))
#print("This tracks as the average error is:", mean_sqr_errors)
#print("\nTake any other entry and the score is:", np.dot(testing_w[-2],Theta))

#    --- Calculate eigenvalues associated with each dimension ---
print("\n--> Eigenvalues <--")
W_nobias = W[:, 1:]
col_means = W_nobias.mean(axis=0)
W_centered = W_nobias - col_means
cov = np.dot(W_centered.T, W_centered) / (W_centered.shape[0]-1)
eigenvalues, eigenvectors = np.linalg.eigh(cov)

print(eigenvalues)
print(min(abs(eigenvalues)))

def new_accuracy(W, removed, testing_w, testing_length):
    shorter_W = np.delete(W, removed, axis=1)
    shorter_Theta = train(shorter_W)
    shorter_testing_w = np.delete(testing_w, removed, axis=1)
    print("siz:", shorter_W.shape)
    #print(shorter_W)
    rsme, r_2 = accuracy(shorter_testing_w, testing_t, testing_length, shorter_Theta)
    return rsme, r_2, shorter_Theta

base_rsme, base_r_2, x = new_accuracy(W, [], testing_w, testing_length)
print("\n\nbaseline rmse:", base_rsme)
print("baseline r_2:", base_r_2)

rsme, r_2, x = new_accuracy(W, [8, 9 , 10], testing_w, testing_length)
print("rmse", rsme)
print("R_2", r_2)

rsme, r_2, x = new_accuracy(W, [5, 6, 7, 8, 9 , 10], testing_w, testing_length)
print("rmse", rsme)
print("R_2", r_2)


print("--")
rsme, r_2, theta = new_accuracy(W, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], testing_w, testing_length)
print("bias")
print("rmse", rsme)
print("R_2", r_2)
rsme, r_2, theta = new_accuracy(W, [0, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], testing_w, testing_length)
print("fixed acidity")
print("rmse", rsme)
print("R_2", r_2)
rsme, r_2, theta = new_accuracy(W, [0, 1, 3, 4, 5, 6, 7, 8, 9, 10, 11], testing_w, testing_length)
print("volatile acidity")
print("rmse", rsme)
print("R_2", r_2)
rsme, r_2, theta = new_accuracy(W, [0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11], testing_w, testing_length)
print("citric acid")
print("rmse", rsme)
print("R_2", r_2)
rsme, r_2, theta = new_accuracy(W, [0, 1, 2, 3, 5, 6, 7, 8, 9, 10, 11], testing_w, testing_length)
print("residual sugar")
print("rmse", rsme)
print("R_2", r_2)
rsme, r_2, theta = new_accuracy(W, [0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 11], testing_w, testing_length)
print("chlorides")
print("rmse", rsme)
print("R_2", r_2)
rsme, r_2, theta = new_accuracy(W, [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11], testing_w, testing_length)
print("free sulfur dioxide")
print("rmse", rsme)
print("R_2", r_2)
rsme, r_2, theta = new_accuracy(W, [0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 11], testing_w, testing_length)
print("total sulfur dioxide")
print("rmse", rsme)
print("R_2", r_2)
rsme, r_2, theta = new_accuracy(W, [0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 11], testing_w, testing_length)
print("density")
print("rmse", rsme)
print("R_2", r_2)
rsme, r_2, theta = new_accuracy(W, [0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 11], testing_w, testing_length)
print("pH")
print("rmse", rsme)
print("R_2", r_2)
rsme, r_2, theta = new_accuracy(W, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11], testing_w, testing_length)
print("sulphates")
print("rmse", rsme)
print("R_2", r_2)
rsme, r_2, theta = new_accuracy(W, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10], testing_w, testing_length)
print("alcohol")
print("rmse", rsme)
print("R_2", r_2)
print("--\n")


rsme, r_2, theta = new_accuracy(W, [1, 2, 3, 4, 5, 6, 7], testing_w, testing_length)
print("removed 7 worst eigenvalues")
print("rmse", rsme)
print("R_2", r_2)
