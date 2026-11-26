import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import BertPreTrainedModel

from .text_encoder import BertTextEncoder
from .modules.perceiver import Perceiver
from .modules.ctc_align import CTCAlign
from .modules.gdaf import GGuidedDAF


class DLSRModel(BertPreTrainedModel):
    def __init__(self, config, args=None):
        super().__init__(config)
        self.num_labels = config.num_labels
        self.d_l = args.d_l
        self.proj_a = nn.Conv1d(args.ACOUSTIC_DIM, self.d_l, kernel_size=1, padding=0, bias=False)
        self.proj_v = nn.Conv1d(args.VISUAL_DIM, self.d_l, kernel_size=1, padding=0, bias=False)
        self.activation = nn.ReLU()
        self.dropout = args.dropout_prob
        self.num_heads = args.num_heads
        self.te_layers = args.te_layers
        self.num_latents = args.num_latents
        self.latent_dim = args.d_l
        self.input_dim = args.d_l
        self.cross_heads = args.num_heads
        self.depth = args.depth
        self.p_attn_dropout = args.p_attn_dropout
        self.p_ff_dropout = args.p_ff_dropout
        self.latent_heads = args.num_heads
        self.latent_dim_head = args.num_heads
        self.cross_dim_head = args.num_heads
        self.gdaf_depth = getattr(args, "gdaf_depth", self.depth)
        self.use_perceiver = getattr(args, "use_perceiver", True)
        self.use_gdaf = getattr(args, "use_gdaf", True)
        self.use_four_view_fusion = getattr(args, "use_four_view_fusion", True)
        self.available_modalities = getattr(args, "available_modalities", "lav")
        self.use_text_modality = "l" in self.available_modalities
        self.use_acoustic_modality = "a" in self.available_modalities
        self.use_visual_modality = "v" in self.available_modalities

        self.bert = BertTextEncoder(config, args)
        self.use_ctc_align = getattr(args, "use_ctc_align", True)
        if self.use_ctc_align:
            self.ctc_align_a = CTCAlign(args.ACOUSTIC_DIM, args.text_length)
            self.ctc_align_v = CTCAlign(args.VISUAL_DIM, args.text_length)

        if self.use_perceiver:
            self.perceiver_l = self._build_perceiver()
            self.perceiver_a = self._build_perceiver()
            self.perceiver_v = self._build_perceiver()
            self.perceiver_g = self._build_perceiver()
        if self.use_gdaf:
            self.gdaf = GGuidedDAF(
                dim=self.d_l,
                max_depth=self.gdaf_depth,
                dropout=self.dropout,
            )

        encoder_layer_all = nn.TransformerEncoderLayer(
            d_model=self.d_l,
            nhead=self.num_heads,
        )
        self.transformer_encoder_all = nn.TransformerEncoder(
            encoder_layer_all,
            num_layers=self.te_layers,
        )

        self.fusion_all = nn.Sequential()
        self.fusion_all.add_module(
            "fusion_layer_all",
            nn.Linear(in_features=self.d_l * 4, out_features=self.d_l),
        )
        self.fusion_all.add_module("fusion_layer_all_dropout", nn.Dropout(self.dropout))
        self.fusion_all.add_module("fusion_layer_all_activation", self.activation)

        self.classifier = nn.Linear(in_features=self.d_l, out_features=self.num_labels)
        self.use_aux_classifier = getattr(args, "gdaf_aux_loss_weight", 0.0) > 0
        self.use_prototype_loss = getattr(args, "prototype_loss_weight", 0.0) > 0
        if self.use_aux_classifier:
            self.aux_classifier = nn.Linear(
                in_features=self.d_l,
                out_features=self.num_labels,
            )
        if self.use_prototype_loss:
            self.class_prototypes = nn.Parameter(
                torch.randn(self.num_labels, self.d_l) * 0.02
            )
        self.init_weights()

    def _build_perceiver(self):
        return Perceiver(
            self.num_latents,
            self.latent_dim,
            self.input_dim,
            self.depth,
            self.cross_heads,
            self.cross_dim_head,
            self.latent_heads,
            self.latent_dim_head,
            self.p_attn_dropout,
            self.p_ff_dropout,
        )

    def _encode_latents(self, x, perceiver=None):
        if self.use_perceiver:
            return perceiver(x, return_embeddings=True)
        return F.adaptive_avg_pool1d(
            x.transpose(1, 2),
            self.num_latents,
        ).transpose(1, 2)

    def _encode_modalities(
        self,
        input_ids,
        visual,
        acoustic,
        attention_mask=None,
        token_type_ids=None,
        position_ids=None,
        head_mask=None,
        inputs_embeds=None,
        output_attentions=None,
        output_hidden_states=None,
    ):
        x_l = self.bert(
            input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            position_ids=position_ids,
            head_mask=head_mask,
            inputs_embeds=inputs_embeds,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
        )

        if self.use_ctc_align:
            acoustic = self.ctc_align_a(acoustic)
            visual = self.ctc_align_v(visual)
        x_a = acoustic.transpose(1, 2)
        x_v = visual.transpose(1, 2)
        proj_x_a = self.proj_a(x_a)
        proj_x_v = self.proj_v(x_v)

        coarse_l = x_l.permute(0, 2, 1)
        coarse_a = proj_x_a.permute(0, 2, 1)
        coarse_v = proj_x_v.permute(0, 2, 1)
        if not self.use_text_modality:
            coarse_l = torch.zeros_like(coarse_l)
        if not self.use_acoustic_modality:
            coarse_a = torch.zeros_like(coarse_a)
        if not self.use_visual_modality:
            coarse_v = torch.zeros_like(coarse_v)
        return coarse_l, coarse_a, coarse_v

    def _fuse(self, coarse_l, coarse_a, coarse_v):
        z_l = self._encode_latents(
            coarse_l,
            getattr(self, "perceiver_l", None),
        )
        z_a = self._encode_latents(
            coarse_a,
            getattr(self, "perceiver_a", None),
        )
        z_v = self._encode_latents(
            coarse_v,
            getattr(self, "perceiver_v", None),
        )
        if not self.use_text_modality:
            z_l = torch.zeros_like(z_l)
        if not self.use_acoustic_modality:
            z_a = torch.zeros_like(z_a)
        if not self.use_visual_modality:
            z_v = torch.zeros_like(z_v)

        coarse_g = torch.cat([coarse_l, coarse_a, coarse_v], dim=1)
        z_g = self._encode_latents(
            coarse_g,
            getattr(self, "perceiver_g", None),
        )
        if self.use_gdaf:
            fused_z = self.gdaf(
                z_g,
                z_l,
                z_a,
                z_v,
                active_modalities=(
                    self.use_text_modality,
                    self.use_acoustic_modality,
                    self.use_visual_modality,
                ),
            )
        else:
            fused_z = torch.stack((z_g, z_l, z_a, z_v), dim=0).mean(dim=0)

        fine_l = z_l.mean(dim=1)
        fine_a = z_a.mean(dim=1)
        fine_v = z_v.mean(dim=1)
        fine_g = fused_z.mean(dim=1)
        aux_logits = self.aux_classifier(fine_g) if self.use_aux_classifier else None

        if self.use_four_view_fusion:
            hidden = torch.stack((fine_l, fine_a, fine_v, fine_g), dim=0)
            hidden = self.transformer_encoder_all(hidden)
            hidden = torch.cat((hidden[0], hidden[1], hidden[2], hidden[3]), dim=1)
            fusion = self.fusion_all(hidden)
        else:
            fusion = fine_g
        logits = self.classifier(fusion)
        return logits, fusion, aux_logits

    def forward(
        self,
        input_ids,
        visual,
        acoustic,
        label_ids,
        attention_mask=None,
        token_type_ids=None,
        position_ids=None,
        head_mask=None,
        inputs_embeds=None,
        labels=None,
        output_attentions=None,
        output_hidden_states=None,
    ):
        coarse_l, coarse_a, coarse_v = self._encode_modalities(
            input_ids,
            visual,
            acoustic,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            position_ids=position_ids,
            head_mask=head_mask,
            inputs_embeds=inputs_embeds,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
        )
        return self._fuse(coarse_l, coarse_a, coarse_v)

    def test(
        self,
        input_ids,
        visual,
        acoustic,
        attention_mask=None,
        token_type_ids=None,
        position_ids=None,
        head_mask=None,
        inputs_embeds=None,
        labels=None,
        output_attentions=None,
        output_hidden_states=None,
    ):
        coarse_l, coarse_a, coarse_v = self._encode_modalities(
            input_ids,
            visual,
            acoustic,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            position_ids=position_ids,
            head_mask=head_mask,
            inputs_embeds=inputs_embeds,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
        )
        return self._fuse(coarse_l, coarse_a, coarse_v)
