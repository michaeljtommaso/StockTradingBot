f = open("avgValues.txt", "r")
avgList = []

for line in f.readlines():
    avg = float(line.rstrip().split(": ")[1].split("%")[0])
    avgList.append(avg)
f.close()

sum = 0
max = avgList[0] 
min = avgList[0]

for avg in avgList:
    sum += avg

    if avg > max:
        max = avg
    
    if avg < min:
        min = avg


average = sum / len(avgList)

print("----------------------------------------------------------------")
print(f"Attempts: {len(avgList)}")
print("----------------------------------------------------------------")
print(f"Average Accuracy {average:.2f}%")
print(f"Max Accuracy: {max:.2f}%")
print(f"Min Accuracy: {min:.2f}%")
print("----------------------------------------------------------------")