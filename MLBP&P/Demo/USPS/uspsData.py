
import numpy
import tangentDistance

class USPSData(object):
    
    def __init__(self, filename):
        self.y = []
        self.x = []
        self.tangents = None
        f = open(filename, "r")
        for line in f:
            items = line.split()
            label = str(int(items[0]) - 1)
            self.y.append(label)
            temp_x = [0] * 256
            for i in range(1, len(items)):
                (index, value) = items[i].split(":")
                temp_x[int(index) - 1] = float(value)
                
            self.x.append(numpy.array(temp_x))
            
        f.close()

    def get_feature(self, index):
        return self.x[index]

    def get_tangent(self, index, normalize=True):
        if self.tangents is None:
            self.tangents = [None] * len(self.x)
        tangent = self.tangents[index]
        if tangent is None:
            tangent = tangentDistance.compute_tangents(
                    self.x[index], normalize=normalize)
            self.tangents[index] = tangent
        return tangent

    def get_label(self, index):
        return self.y[index]

    def get_data_size(self):
        return len(self.x)
