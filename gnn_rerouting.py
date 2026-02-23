# ======= VS CODE: GNN-based rerouting (edge prediction) =======

import os, math, random
import pandas as pd
import numpy as np
import networkx as nx
from math import radians, cos, sin, asin, sqrt
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error

import torch
import torch.nn.functional as F
from torch import nn

from torch_geometric.data import Data
from torch_geometric.nn import SAGEConv

import folium

print("libs loaded")

# -------------------------------------------------------
# 1) Haversine distance (km)
# -------------------------------------------------------
def haversine_km(lat1, lon1, lat2, lon2):
    lon1, lat1, lon2, lat2 = map(radians, [lon1, lat1, lon2, lat2])
    dlon = lon2 - lon1
    dlat = lat2 - lat1
    a = sin(dlat/2)**2 + cos(lat1)*cos(lat2)*sin(dlon/2)**2
    return 6371 * 2 * asin(sqrt(a))

# -------------------------------------------------------
# 2) Load data from local folder
# -------------------------------------------------------
DATA_DIR = r"./DATA/star_schema"   # <<<<<<<<< CHANGE THIS IF NEEDED
ports_df = pd.read_csv(os.path.join(DATA_DIR, "dim_ports.csv"))
fact_df = pd.read_csv(os.path.join(DATA_DIR, "fact_supplychain.csv"))

print("ports_df:", ports_df.columns)
print("fact_df:", fact_df.columns)

if 'latitude' not in ports_df.columns and 'lat' in ports_df.columns:
    ports_df = ports_df.rename(columns={'lat':'latitude','lon':'longitude'})

# -------------------------------------------------------
# 3) Build nodes
# -------------------------------------------------------
ports_df['port_id'] = ports_df['port_id'].astype(int)
node_list = ports_df[['port_id','port_name','latitude','longitude']].drop_duplicates()
node_list = node_list.set_index('port_id')

port_ids = list(node_list.index)
n_nodes = len(port_ids)
print("n_nodes:", n_nodes)

# -------------------------------------------------------
# 4) Build KNN edges
# -------------------------------------------------------
from sklearn.neighbors import NearestNeighbors
coords = node_list[['latitude','longitude']].values

k = 6
nbrs = NearestNeighbors(
    n_neighbors=min(k+1, len(coords)),
    metric='haversine',
    algorithm='ball_tree'
).fit(np.radians(coords))

distances, indices = nbrs.kneighbors(np.radians(coords))

edge_pairs = set()
for i, neighs in enumerate(indices):
    src_id = node_list.index[i]
    for j in neighs[1:]:
        dst_id = node_list.index[j]
        a = (min(src_id, dst_id), max(src_id, dst_id))
        edge_pairs.add(a)

edge_pairs = list(edge_pairs)
print("Edges built:", len(edge_pairs))

# -------------------------------------------------------
# 5) Convert edge list → PyTorch tensors
# -------------------------------------------------------
edge_index = [[], []]
edge_attrs = []

for u, v in edge_pairs:
    lat_u, lon_u = node_list.loc[u, ['latitude','longitude']]
    lat_v, lon_v = node_list.loc[v, ['latitude','longitude']]
    d_km = haversine_km(lat_u, lon_u, lat_v, lon_v)

    # forward edge
    edge_index[0].append(port_ids.index(u))
    edge_index[1].append(port_ids.index(v))
    edge_attrs.append([d_km])

    # reverse edge
    edge_index[0].append(port_ids.index(v))
    edge_index[1].append(port_ids.index(u))
    edge_attrs.append([d_km])

edge_index = torch.tensor(edge_index, dtype=torch.long)
edge_attr = torch.tensor(edge_attrs, dtype=torch.float)

# -------------------------------------------------------
# 6) Build node features
# -------------------------------------------------------
if 'port_name' in fact_df.columns:
    numeric_cols = [
        c for c in fact_df.columns
        if fact_df[c].dtype in [np.float64, np.float32, np.int64, np.int32]
    ]
    pgroup = fact_df.groupby('port_name')[numeric_cols].mean().reset_index()
    node_feat_df = node_list.reset_index().merge(
        pgroup, how='left', on='port_name'
    ).fillna(0)
else:
    numeric_cols = [
        c for c in fact_df.columns
        if fact_df[c].dtype in [np.float64, np.float32, np.int64, np.int32]
    ]
    pgroup = fact_df.groupby('port_id')[numeric_cols].mean().reset_index()
    node_feat_df = node_list.reset_index().merge(
        pgroup, how='left', on='port_id'
    ).fillna(0)

node_feature_cols = [
    c for c in node_feat_df.columns
    if c not in ['port_id','port_name','latitude','longitude']
]
x = torch.tensor(node_feat_df[node_feature_cols].values, dtype=torch.float)

print("Node features:", x.shape)

# -------------------------------------------------------
# 7) Build edge targets (y)
# -------------------------------------------------------
if 'delay_probability' in fact_df.columns:
    latest = fact_df.sort_values('date').groupby('port_name').tail(1)
    latest_map = latest.set_index('port_name')['delay_probability'].to_dict()

    y_list = []
    names = node_feat_df['port_name'].tolist()

    for ei in range(edge_index.shape[1]):
        s = names[edge_index[0, ei].item()]
        d = names[edge_index[1, ei].item()]
        y_list.append((latest_map.get(s, 0) + latest_map.get(d, 0)) / 2)

    y = torch.tensor(y_list, dtype=torch.float).unsqueeze(1)
else:
    print("No delay_probability: generating synthetic labels.")
    y = torch.rand(edge_index.shape[1], 1)

# -------------------------------------------------------
# 8) Build PyG Data
# -------------------------------------------------------
data = Data(
    x=x,
    edge_index=edge_index,
    edge_attr=edge_attr,
    y=y
)
print(data)

# -------------------------------------------------------
# 9) Train/val/test split
# -------------------------------------------------------
num_edges = edge_index.shape[1]
all_idx = np.arange(num_edges)

train_idx, test_idx = train_test_split(all_idx, test_size=0.2, random_state=42)
train_idx, val_idx = train_test_split(train_idx, test_size=0.2, random_state=1)

# -------------------------------------------------------
# 10) GNN Model
# -------------------------------------------------------
class EdgePredictor(nn.Module):
    def __init__(self, node_dim, edge_dim, hidden=128):
        super().__init__()
        self.conv1 = SAGEConv(node_dim, hidden)
        self.conv2 = SAGEConv(hidden, hidden)
        self.edge_mlp = nn.Sequential(
            nn.Linear(hidden*2 + edge_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1)
        )

    def forward(self, x, edge_idx, eattr):
        h = F.relu(self.conv1(x, edge_idx))
        h = F.relu(self.conv2(h, edge_idx))

        s = edge_idx[0]
        d = edge_idx[1]

        es = h[s]
        ed = h[d]
        emb = torch.cat([es, ed, eattr], dim=1)
        return self.edge_mlp(emb)

device = "cuda" if torch.cuda.is_available() else "cpu"
model = EdgePredictor(x.shape[1], edge_attr.shape[1]).to(device)

opt = torch.optim.Adam(model.parameters(), lr=1e-3)
loss_fn = nn.MSELoss()

# move data to device
data = data.to(device)

# -------------------------------------------------------
# 11) Train
# -------------------------------------------------------
EPOCHS = 50
for ep in range(1, EPOCHS+1):
    model.train()
    opt.zero_grad()

    pred = model(data.x, data.edge_index, data.edge_attr).squeeze(1)
    loss = loss_fn(pred[train_idx], data.y.squeeze(1)[train_idx])

    loss.backward()
    opt.step()

    if ep % 10 == 0:
        val_pred = pred[val_idx].cpu().detach().numpy()
        val_true = data.y[val_idx].cpu().numpy()
        mae = np.mean(np.abs(val_pred - val_true))
        print(f"Epoch {ep}  loss={loss.item():.4f}  val_MAE={mae:.4f}")

# -------------------------------------------------------
# 12) Predict all edges
# -------------------------------------------------------
model.eval()
with torch.no_grad():
    all_pred = model(data.x, data.edge_index, data.edge_attr).squeeze(1).cpu().numpy()

y_all = data.y.squeeze(1).cpu().numpy()

mae = mean_absolute_error(y_all[test_idx], all_pred[test_idx])
rmse = np.sqrt(mean_squared_error(y_all[test_idx], all_pred[test_idx]))

print("\nTEST MAE:", mae)
print("TEST RMSE:", rmse)

# -------------------------------------------------------
# 13) Build NetworkX graph with predicted weight
# -------------------------------------------------------
G = nx.DiGraph()

names = node_feat_df['port_name'].tolist()
latitudes = node_feat_df['latitude'].tolist()
longitudes = node_feat_df['longitude'].tolist()

for i in range(len(names)):
    G.add_node(i,
        port_name=names[i],
        latitude=float(latitudes[i]),
        longitude=float(longitudes[i])
    )

for ei in range(edge_index.shape[1]):
    u = int(edge_index[0, ei])
    v = int(edge_index[1, ei])
    pred_d = float(all_pred[ei])
    dist_km = float(edge_attr[ei, 0].cpu().numpy())

    weight = 0.7 * pred_d + 0.3 * (dist_km / (dist_km + 1))
    G.add_edge(u, v, weight=weight, pred_delay=pred_d, distance_km=dist_km)

# -------------------------------------------------------
# 14) Shortest Path Example
# -------------------------------------------------------
src = 0
dst = min(5, len(names)-1)

path = nx.shortest_path(G, source=src, target=dst, weight='weight')

print("\nShortest path:", path)
print("Port names:", [names[p] for p in path])

# -------------------------------------------------------
# 15) Folium map (VS Code version)
# -------------------------------------------------------
route_coords = [(latitudes[p], longitudes[p]) for p in path]

m = folium.Map(location=[np.mean(latitudes), np.mean(longitudes)], zoom_start=3)

for i in range(len(names)):
    folium.CircleMarker(
        location=[latitudes[i], longitudes[i]],
        radius=3,
        tooltip=names[i]
    ).add_to(m)

folium.PolyLine(route_coords, weight=4).add_to(m)

# Save map
m.save("route_map.html")
print("Map saved as route_map.html")
