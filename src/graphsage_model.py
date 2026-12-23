
import torch
import torch.nn as nn
import torch.nn.functional as F


class RelationSAGEConv(nn.Module):

    def __init__(self, input_dim, output_dim, num_relations, dropout=0.2):
        super().__init__()

        self.self_linear = nn.Linear(input_dim, output_dim)

        self.relation_linear = nn.ModuleList([
            nn.Linear(input_dim, output_dim, bias=False)
            for _ in range(num_relations)
        ])

        self.norm = nn.LayerNorm(output_dim)
        self.dropout = nn.Dropout(dropout)

        self.residual = (
            nn.Identity()
            if input_dim == output_dim
            else nn.Linear(input_dim, output_dim, bias=False)
        )

    def forward(self, x, edge_index, edge_type):

        source, target = edge_index

        num_nodes = x.size(0)
        output_dim = self.self_linear.out_features

        aggregated = torch.zeros(
            num_nodes, output_dim, device=x.device
        )

        active_relations = torch.zeros(
            num_nodes, 1, device=x.device
        )

        for relation_id in range(len(self.relation_linear)):

            mask = edge_type == relation_id

            if not torch.any(mask):
                continue

            rel_source = source[mask]
            rel_target = target[mask]

            messages = self.relation_linear[relation_id](
                x[rel_source]
            )

            relation_agg = torch.zeros_like(aggregated)

            degree = torch.zeros(
                num_nodes, 1, device=x.device
            )

            relation_agg.index_add_(
                0, rel_target, messages
            )

            degree.index_add_(
                0,
                rel_target,
                torch.ones(
                    len(rel_target), 1, device=x.device
                )
            )

            relation_agg /= degree.clamp(min=1)

            aggregated += relation_agg
            active_relations += (degree > 0).float()

        aggregated /= active_relations.clamp(min=1)

        output = self.self_linear(x) + aggregated

        output = output + self.residual(x)

        output = self.norm(output)
        output = F.relu(output)
        output = self.dropout(output)

        return output


class GraphSAGE(nn.Module):

    def __init__(
        self,
        input_dim=75,
        hidden_dim=64,
        embedding_dim=32,
        num_relations=14,
        dropout=0.2
    ):
        super().__init__()

        self.layer1 = RelationSAGEConv(
            input_dim, hidden_dim, num_relations, dropout
        )

        self.layer2 = RelationSAGEConv(
            hidden_dim, embedding_dim, num_relations, dropout
        )

        self.input_projection = nn.Linear(
            input_dim, embedding_dim
        )

        self.output_norm = nn.LayerNorm(embedding_dim)

    def forward(self, x, edge_index, edge_type):

        initial = self.input_projection(x)

        x = self.layer1(x, edge_index, edge_type)
        x = self.layer2(x, edge_index, edge_type)

        return self.output_norm(x + initial)


class LinkPredictor(nn.Module):

    def __init__(self, embedding_dim=32, dropout=0.2):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(embedding_dim * 4, 128),
            nn.ReLU(),
            nn.Dropout(dropout),

            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(dropout),

            nn.Linear(64, 1)
        )

    def forward(self, drug_embeddings, disease_embeddings):

        interaction = drug_embeddings * disease_embeddings
        difference = torch.abs(
            drug_embeddings - disease_embeddings
        )

        combined = torch.cat(
            [
                drug_embeddings,
                disease_embeddings,
                interaction,
                difference
            ],
            dim=1
        )

        return self.network(combined).squeeze(1)
