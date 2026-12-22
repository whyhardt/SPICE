"""kolff2025 (chimpanzee grooming): the SPICE model, for both perspectives and for received and given acts.

Every interaction is read twice (data_kolff2025.py): from the approached
ape's and from the approacher's point of view. The participant is the focal ape; the model
predicts whether its next act is grooming (item 1) or not (item 0, reference logit 0), scored
only on events where it acts next. Fitted as one group model (n_participants=1).

Four modules, each with its own state, split by who acts and by what is done:
  value_negotiation_received -- the partner's negotiation categories
  value_negotiation_given    -- the participant's own negotiation categories
  value_grooming_received    -- the partner's preparation and grooming acts
  value_grooming_given       -- the participant's own preparation and grooming acts
The grooming logit is the sum of the four states and a groom bias (SpiceConfig.constants, from the
embedding; shared by SPICE-RNN and SPICE-EQ, one parameter). The modules have no bias themselves (no RNN
feature bias, no SINDy constant; 2026-12-15): their constants all add into the groom logit, so only their
sum is identified, and without any of them the grooming_given module collapsed. Rank, role and ape
embeddings are not inputs: on held-out dyads they added no predictive information beyond the act
sequence, also not for a turn-taking or dyad-level target (results/setup_checks/README.md).
"""

import torch

from spice import BaseModel, SpiceConfig
from weinhardt2026.studies.kolff2025.data_kolff2025 import ADDITIONAL_INPUTS


GROOM = 1       # item that carries the logit; item 0 (not groom) is the reference
# 0/1 inputs (an act of the category happened): their squares are left out of the equations
BINARY_SIGNALS = (
    'grooming_solicitation', 'self_reposition', 'directed_scratch', 'reposition_body', 'grooming_process', 'grooming',
    'own_grooming_solicitation', 'own_self_reposition', 'own_directed_scratch', 'own_reposition_body',
    'own_grooming_process', 'own_grooming',
)
# never 1 together (an ape acts with at most one category per event): their products are left out
EXCLUSIVE_GROUPS = [
    {'grooming_solicitation', 'self_reposition', 'directed_scratch'},
    {'own_grooming_solicitation', 'own_self_reposition', 'own_directed_scratch'},
    {'reposition_body', 'grooming_process', 'grooming'},
    {'own_reposition_body', 'own_grooming_process', 'own_grooming'},
]


CONFIG = SpiceConfig(
    discovered_modules={
        'negotiation_received': [
            'grooming_solicitation',
            'self_reposition',
            'directed_scratch',
            ],
        'negotiation_given': [
            'own_grooming_solicitation',
            'own_self_reposition',
            'own_directed_scratch',
            ],
        'grooming_received': [
            'reposition_body',
            'grooming_process',
            'grooming',
            ],
        'grooming_given': [
            'own_reposition_body',
            'own_grooming_process',
            'own_grooming',
            ],
        },
    memory_state={
        'value_negotiation_received': 0,
        'value_negotiation_given': 0,
        'value_grooming_received': 0,
        'value_grooming_given': 0,
    },
    constants={'groom_bias': None},
    additional_inputs=ADDITIONAL_INPUTS,
)


class SpiceModel(BaseModel):
    """Negotiation and grooming states, each split by who acted, plus a groom bias, read out as
    P(participant grooms next)."""

    def __init__(self, **kwargs):
        """Create the participant embedding and the modules.

        Args:
            **kwargs (Any): Arguments of ``BaseModel``.
        """
        super().__init__(**kwargs)

        self.participant_embedding = self.setup_embedding(num_embeddings=self.n_participants)

        for module in self.spice_config.discovered_modules:
            self.setup_module(key_module=module, include_bias=False)

        self.mask_redundant_terms(BINARY_SIGNALS, EXCLUSIVE_GROUPS)

    def forward(self, inputs: torch.Tensor,
                prev_state: dict[str, torch.Tensor] | None = None) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Run the model over all trials.

        Args:
            inputs (torch.Tensor, float, (B, T, 1, F) or (E, B, T, 1, F)): Input features, xs of a SpiceDataset.
            prev_state (dict[str, torch.Tensor] | None, (1, E, B, I) per state): Memory states to start from. None:
                initial states.

        Returns:
            logits (torch.Tensor, float, (E, B, T, 1, 2)): Logits of [not groom, groom].
            state (dict[str, torch.Tensor], float, (1, E, B, I) per state): Memory states after the last trial.
        """

        spice_signals = self.init_forward_pass(inputs, prev_state)

        participant_embedding = self.participant_embedding(spice_signals.participant_ids)

        mask_groom = torch.zeros_like(spice_signals.logits[0])
        mask_groom[..., GROOM] = 1

        # [1, E, B, 1] -> on the groom logit only; not grooming stays at logit 0
        groom_bias = self.call_module(key_module='groom_bias', participant_embedding=participant_embedding)[0] * mask_groom

        for trial in spice_signals.trials:

            signals = spice_signals.additional_inputs

            self.call_module(
                key_module='negotiation_received',
                key_state='value_negotiation_received',
                action_mask=mask_groom,
                inputs=(
                    signals['partner_grooming_solicitation'][trial],
                    signals['partner_self_reposition'][trial],
                    signals['partner_directed_scratch'][trial],
                    ),
                participant_index=spice_signals.participant_ids,
                participant_embedding=participant_embedding,
            )

            self.call_module(
                key_module='negotiation_given',
                key_state='value_negotiation_given',
                action_mask=mask_groom,
                inputs=(
                    signals['self_grooming_solicitation'][trial],
                    signals['self_self_reposition'][trial],
                    signals['self_directed_scratch'][trial],
                    ),
                participant_index=spice_signals.participant_ids,
                participant_embedding=participant_embedding,
            )

            self.call_module(
                key_module='grooming_received',
                key_state='value_grooming_received',
                action_mask=mask_groom,
                inputs=(
                    signals['partner_reposition_body'][trial],
                    signals['partner_grooming_process'][trial],
                    signals['partner_groom'][trial],
                    ),
                participant_index=spice_signals.participant_ids,
                participant_embedding=participant_embedding,
            )

            self.call_module(
                key_module='grooming_given',
                key_state='value_grooming_given',
                action_mask=mask_groom,
                inputs=(
                    signals['self_reposition_body'][trial],
                    signals['self_grooming_process'][trial],
                    signals['self_groom'][trial],
                    ),
                participant_index=spice_signals.participant_ids,
                participant_embedding=participant_embedding,
            )

            spice_signals.logits[trial] = \
                + groom_bias \
                + self.state['value_negotiation_received'] \
                + self.state['value_negotiation_given'] \
                + self.state['value_grooming_received'] \
                + self.state['value_grooming_given']

        spice_signals = self.post_forward_pass(spice_signals)
        return spice_signals.logits, self.get_state()
