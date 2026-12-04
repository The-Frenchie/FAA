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
w_header = ["bias"]+ w_row[0]
t_header = t_row[0]
del w_row[0]
del t_row[0]

print("\n--> Split data into training and testing <--")
print("length of w_row:", len(w_row))
training_length = int(len(w_row) * 0.8)
testing_length = len(w_row) - training_length

#Definition of the testing Matrices
testing_w = np.array(w_row[training_length-1 : ], dtype=float)
testing_t = np.array(t_row[training_length-1 : ], dtype=float)
print("test w matrix size:", testing_w.shape)
print("test t matrix size:", testing_t.shape)

#Definition of the training Matrices
W = np.array(w_row[0 : training_length-1], dtype=float)
T = np.array(t_row[0 : training_length-1], dtype=float)
print("training w matrix size:", W.shape)
print("training t matrix size:", T.shape)
#print(w_header)
#print(t_header)
#We add the bias
W = np.hstack([np.ones((W.shape[0], 1)), W])
testing_w = np.hstack([np.ones((testing_w.shape[0], 1)), testing_w])
#Training
print("\n--> Train model on training data <--")
print("no regularisation variable used")

Wt = W.T
inv_W_Wt = np.linalg.inv(np.dot(Wt, W))
#print(inv_W_Wt.shape)
Theta = np.dot(inv_W_Wt, np.dot(Wt, T)) #Optimal Theta (as in class)
print("hyperplane co-efficients:\n", Theta)
print("shape of Theta:", Theta.shape)

#Test
print("\n--> Test accuracy on testing data <--")
prediction = np.dot(testing_w, Theta)
error = testing_t - prediction
sqr_error = error ** 2
summed_sqr_errors = sqr_error.sum()
mean_sqr_errors = summed_sqr_errors/testing_length
abs_error = np.abs(error)
abs_error_sorted = np.sort(abs_error, axis = 0)
print("summed square errors is:", summed_sqr_errors)
print("testing length:", testing_length)
print("average square errors:", mean_sqr_errors)
y_bar = testing_t.sum()/testing_t.shape[0]
ss_tot = ((testing_t - y_bar)**2).sum()

R_2 = 1 - mean_sqr_errors / ss_tot
print("R^2:", R_2)


#ANALISIS OF ERROR ON THE FIRST ITERATION
print("\n \n \n \n ################")
print(f"max absolute error : {abs_error.max()}")
print(f"min absolute error : {abs_error.min()}")
print(f"10 worst absolute error : {abs_error_sorted[-10:]}")
print("We see that one point has a big error compared to the rest, lets try to se why.")
point_max = np.where(error == -abs_error.max()) #=828
#print(error[828])
#print(testing_w[828])
x = testing_w[828]
print("It is the wine number 828 that has the biggest error (2points more than those just behind!)")
print("Lets check if his weigths are particularly off")
mu, sigma = W.mean(axis=0), W.std(axis=0)
z = (x[1:] - mu[1:]) / sigma[1:]
for name, val, zi in zip(w_header[1:], x[1:], z):
    print(f"{name:25s} {val:10.3f}   z = {zi:+.1f}")
print("We can see that the values corelated to the sulfure dioxide are way to big, what a strange wine! So lets just try again without this value to see how much error we lose!")

#New testing set
testing_w_star = np.delete(testing_w, 828, axis=0)
testing_t_star = np.delete(testing_t, 828, axis=0)

prediction_star = np.dot(testing_w_star, Theta)
error_star = testing_t_star - prediction_star
sqr_error_star = error_star ** 2
summed_sqr_errors_star = sqr_error_star.sum()
mean_sqr_errors_star = summed_sqr_errors_star/(testing_length-1)

print(f"New mean square error {round(mean_sqr_errors_star,5)}, before : {round(mean_sqr_errors,5)}. so we gain {round(mean_sqr_errors - mean_sqr_errors_star,5)} points ;"
      f" equivalent to {round((1-mean_sqr_errors_star/mean_sqr_errors)*100,5)}%")


###Search of what feature are not important
"""print("\n \n \n \n ################")
sigma_x = W.std(axis=0)
sigma_y = T.std()
theta_std = Theta.ravel() * sigma_x / sigma_y

n, p = W.shape
res = T - W @ Theta
sigma2 = (res ** 2).sum() / (n - p)            # variance du bruit
se = np.sqrt(sigma2 * np.diag(inv_W_Wt))       # erreur standard de chaque theta_j
t = Theta.ravel() / se
"""


