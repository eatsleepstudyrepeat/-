"""Создаёт группу, которая открывает рабочие страницы технолога."""

from django.db import migrations


def create_technologist_group(apps, schema_editor):
    group = apps.get_model("auth", "Group")
    group.objects.using(schema_editor.connection.alias).get_or_create(name="Технолог хранения")


class Migration(migrations.Migration):
    dependencies = [
        ("auth", "0012_alter_user_first_name_max_length"),
        ("storage", "0001_initial"),
    ]
    operations = [migrations.RunPython(create_technologist_group, migrations.RunPython.noop)]
